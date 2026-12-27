"""One simulated D435i: colour image and depth aligned to it, as realsense2_camera sends them.

Depth is made where the real device makes it. The scene is rendered from both infrared
imagers at the depth profile, points one imager cannot see are lost (stereo shadow),
noise is added there, and the result is aligned to the colour image the way
librealsense does it (rs2_align: every depth pixel fills its footprint, nearest wins).
"""
import cv2
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from virtual_cell import BASELINE, CAMERAS, DEPTH_X

# Fitted to flat part tops in the saved real scans, see tools/fit_virtual_depth.py.
DISPARITY_NOISE = .035   # px, correlated over the matching window
# Bumps that stay while the arm stands still, so a five-frame median keeps them:
# (depth pixels, m at 0.6 m). They tilt a 17 mm patch of a flat top by about 5 degrees.
WAVES = ((12, .0012), (48, .0006))
GRAZING = 4.5            # tan of the incidence angle beyond which matches fail
GRAZING_LOSS = .65
# Outlines. With fewer losses the parts measure 2 mm wider than in the saved real scans.
FLYING = .10             # share of edge pixels landing between front and back
EDGE_LOSS = .90          # share of edge pixels without a match
LENS, GRAIN = 1.2, 2.    # px blur and grey levels of noise of the colour image
EDGE = .012              # m, depth step that counts as an edge


class Renderer:
    """Colour and metric depth of any named camera from one GL context.

    mujoco.Renderer keeps a context per image size. Several of them with full HD
    buffers returned empty depth on this GPU.
    """

    def __init__(self, model):
        self.model = model
        glob = model.vis.global_
        self.gl = mujoco.GLContext(glob.offwidth, glob.offheight)
        self.gl.make_current()
        self.scene = mujoco.MjvScene(model, maxgeom=2000)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = (1, 1, 1, 0, 0, 0)   # hides collision shapes and camera housings
        self.option.sitegroup[:] = 0
        self.held = None    # {camera: pixels} while a caller declares the scene still

    def render(self, data, camera, size, depth=False):
        if self.held is None:
            return self.draw(data, camera, size, depth)
        if camera not in self.held:
            self.held[camera] = self.draw(data, camera, size, depth)
        return self.held[camera]

    def draw(self, data, camera, size, depth):
        self.gl.make_current()
        self.camera.fixedcamid = self.model.camera(camera).id
        rect = mujoco.MjrRect(0, 0, *size)
        mujoco.mjv_updateScene(self.model, data, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL,
                               self.scene)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = not depth
        mujoco.mjr_render(rect, self.scene, self.context)
        if not depth:
            image = np.empty((size[1], size[0], 3), np.uint8)
            mujoco.mjr_readPixels(image, None, rect, self.context)
            return image[::-1]
        z = np.empty((size[1], size[0]), np.float32)
        mujoco.mjr_readPixels(None, z, rect, self.context)
        near = self.model.vis.map.znear*self.model.stat.extent
        far = self.model.vis.map.zfar*self.model.stat.extent
        # Reversed depth: 1 at the near plane, 0 at the far plane.
        return (near*far/(near + z[::-1].astype(np.float64)*(far - near))).astype(np.float32)

    def close(self):
        self.context.free()
        self.gl.free()


class D435i:
    def __init__(self, renderer, key, seed=0, noise=True):
        self.renderer, self.key, self.noise = renderer, key, noise
        self.spec = CAMERAS[key]
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.random = torch.Generator(self.device).manual_seed(seed)
        self.wave = self.grain = None
        # The spread of a pixel footprint: colour pixels per depth pixel at most.
        self.fill = int(np.ceil(self.spec['color'][2]/self.spec['depth'][2])) + 1

    def color(self, data):
        image = self.renderer.render(data, self.key+'_color', self.spec['color'][:2])
        if not self.noise:
            return image
        if self.grain is None:
            # One field, shifted at random per frame: new noise for every vote at little cost.
            field = np.random.default_rng(1).normal(0, GRAIN, (image.shape[0]+64, image.shape[1]+64, 3))
            self.grain = [np.clip(np.round(sign*field), 0, 255).astype(np.uint8) for sign in (1, -1)]
        y, x = np.random.randint(0, 64, 2)
        up, down = [g[y:y+image.shape[0], x:x+image.shape[1]] for g in self.grain]
        return cv2.subtract(cv2.add(cv2.GaussianBlur(np.ascontiguousarray(image), (0, 0), LENS), up), down)

    def infrared_depth(self, data, side):
        z = torch.from_numpy(self.renderer.render(data, f'{self.key}_ir_{side}', self.spec['depth'][:2], depth=True))
        z = z.to(self.device, copy=True)
        z[(z > 10.) | ~torch.isfinite(z)] = 0.
        return z

    def normal(self, shape):
        return torch.randn(shape, generator=self.random, device=self.device)

    def smooth(self, shape, sigma):
        """Unit-variance noise correlated over sigma pixels."""
        step = max(1, int(sigma))
        small = self.normal((1, 1, shape[0]//step + 3, shape[1]//step + 3))
        field = F.interpolate(small, scale_factor=step, mode='bicubic', align_corners=False)[0, 0]
        field = field[step:step+shape[0], step:step+shape[1]]
        return field/field.std()

    def settle(self):
        """A new pose sees a new systematic error."""
        self.wave = None

    def raw_depth(self, data):
        """Metres at the left imager, 0 where the stereo match fails."""
        left = self.infrared_depth(data, 'left')
        if not self.noise:
            return left
        right = self.infrared_depth(data, 'right')
        h, w = left.shape
        fx = self.spec['depth'][2]
        v, u = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing='ij')
        valid = left > self.spec['near']
        z = torch.where(valid, left, torch.ones_like(left))
        # Seen by the right imager too?
        other = torch.round(u - fx*BASELINE/z).long()
        inside = other >= 0
        seen = right[v, other.clamp(min=0)]
        valid &= inside & (seen > z - .006 - .01*z)
        # Grazing walls.
        dx = F.pad((z[:, 2:] - z[:, :-2])/2, (1, 1))*fx/z
        dy = F.pad(((z[2:] - z[:-2])/2)[None], (0, 0, 1, 1))[0]*fx/z
        slope = torch.hypot(dx, dy)
        local = -F.max_pool2d(-z[None, None], 3, 1, 1)[0, 0], F.max_pool2d(z[None, None], 3, 1, 1)[0, 0]
        edge = local[1] - local[0] > EDGE + .02*z
        draw = torch.rand(z.shape, generator=self.random, device=self.device)
        valid &= ~((slope > GRAZING) & ~edge & (draw < GRAZING_LOSS))
        disparity = DISPARITY_NOISE*(.8*self.smooth(z.shape, 3) + .6*self.normal(z.shape))
        if self.wave is None:
            self.wave = sum(size*self.smooth(z.shape, scale) for scale, size in WAVES)
        out = z + z*z/(fx*BASELINE)*disparity*(1 + slope.clamp(max=3.)) + (z/.6)**2*self.wave
        mix = local[0] + torch.rand(z.shape, generator=self.random, device=self.device)*(local[1]-local[0])
        fly = edge & (draw < FLYING)
        out = torch.where(fly, mix, out)
        valid &= ~(edge & (draw > 1 - EDGE_LOSS))
        return torch.where(valid, torch.round(out*1000)/1000, torch.zeros_like(out))

    def aligned(self, depth):
        """uint16 millimetres in the colour image."""
        cw, ch, fx, fy, cx, cy = self.spec['color']
        dw, dh, dfx, dfy, dcx, dcy = self.spec['depth']
        v, u = torch.nonzero(depth > 0, as_tuple=True)
        z = depth[v, u]

        def corner(offset):
            x = ((u + offset - dcx)/dfx*z + DEPTH_X)/z*fx + cx
            y = (v + offset - dcy)/dfy*fy + cy
            return torch.floor(x + .5).long(), torch.floor(y + .5).long()

        x0, y0 = corner(-.5)
        x1, y1 = corner(.5)
        out = torch.full((ch*cw,), 65535, dtype=torch.int32, device=self.device)
        value = torch.round(z*1000).int()
        for j in range(self.fill):
            for i in range(self.fill):
                x, y = x0+i, y0+j
                ok = (x <= x1) & (y <= y1) & (x >= 0) & (y >= 0) & (x < cw) & (y < ch)
                out.scatter_reduce_(0, (y*cw + x)[ok], value[ok], 'amin')
        out[out == 65535] = 0
        return out.view(ch, cw).cpu().numpy().astype('<u2')

    def depth(self, data):
        return self.aligned(self.raw_depth(data))
