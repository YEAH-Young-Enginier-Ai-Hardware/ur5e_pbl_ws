"""Isolated read-only WebGL process. No ROS context, network listener or control API."""
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from xml.etree import ElementTree

from ament_index_python.packages import get_package_share_directory


def real_chain(config):
    """Use the same calibrated chain as MoveIt for the TCP, wrist camera and fingers."""
    data = subprocess.check_output([
        'xacro', str(config/'urdf/ur5e_ag95_real.urdf.xacro'), 'ur_type:=ur5e', 'name:=ur5e',
        f'kinematics_params:={config}/config/real/ur5e_kinematics.yaml', 'robot_ip:=127.0.0.1'],
        timeout=10)
    root = ElementTree.fromstring(data)

    def vector(node, key, default='0 0 0'):
        return [float(v) for v in (node.get(key, default) if node is not None else default).split()]

    joints = []
    for node in root.findall('joint'):
        origin = node.find('origin')
        joints.append(dict(name=node.get('name'), type=node.get('type'),
                           parent=node.find('parent').get('link'), child=node.find('child').get('link'),
                           xyz=vector(origin, 'xyz'), rpy=vector(origin, 'rpy'),
                           axis=vector(node.find('axis'), 'xyz', '1 0 0')))
    pads = {}
    for side in ('left', 'right'):
        link = f'ag95_{side}_finger_pad'
        origin = root.find(f"./link[@name='{link}']/visual/origin")
        pads[link] = dict(xyz=vector(origin, 'xyz'), rpy=vector(origin, 'rpy'))
    return dict(joints=joints, pads=pads)


def page():
    assets = Path(get_package_share_directory('pbl_task'))/'view'
    config = Path(get_package_share_directory('ur5e_ag95_moveit_config'))
    def encoded(path):
        return base64.b64encode(path.read_bytes()).decode('ascii')
    return ((assets/'cell.html').read_text()
            .replace('__ROBOT__', (assets/'robot.json').read_text())
            .replace('__GRID__', (assets/'grid.json').read_text())
            .replace('__REAL__', json.dumps(real_chain(config)))
            .replace('__TIP__', encoded(config/'urdf/B_A_Gripper_Tip.stl'))
            .replace('__THREE__', encoded(assets/'three.module.min.js'))
            .replace('__SCRIPT__', (assets/'cell.js').read_text()))


def main(fd, xid):
    os.environ['GDK_BACKEND'] = 'x11'
    import gi
    gi.require_version('Gtk', '3.0')
    gi.require_version('GdkX11', '3.0')
    gi.require_version('WebKit2', '4.0')
    from gi.repository import Gtk, GLib, Gdk, GdkX11, WebKit2

    pipe = socket.socket(fileno=fd)
    pipe.setblocking(False)
    window = Gtk.Window(type=Gtk.WindowType.POPUP)
    view = WebKit2.WebView()
    view.set_background_color(Gdk.RGBA(16/255, 30/255, 48/255, 1.))
    view.get_settings().set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.ALWAYS)
    view.get_settings().set_enable_webgl(True)
    view.connect('context-menu', lambda *_: True)
    view.connect('web-process-terminated', lambda *_: Gtk.main_quit())
    window.add(view)
    window.realize()
    parent = GdkX11.X11Window.foreign_new_for_display(Gdk.Display.get_default(), xid)
    if parent is None:
        return
    window.get_window().reparent(parent, 0, 0)
    # The Tk-embedded X11 child receives no window-manager frame acknowledgements.
    # Waiting for them can freeze GTK on the first blank frame even after WebGL loads.
    window.get_window().set_frame_sync_enabled(False)
    window.resize(parent.get_width(), parent.get_height())
    window.show_all()
    view.load_html(page(), None)
    partial = bytearray()
    pending = {}
    busy = False

    def finished(web, result, *_):
        nonlocal busy
        busy = False
        try:
            web.evaluate_javascript_finish(result)
        except GLib.Error as exc:
            print(f'Cell view update failed: {exc}', file=sys.stderr)
            Gtk.main_quit()

    def tick():
        nonlocal busy
        try:
            chunk = pipe.recv(262144)
            if not chunk:
                Gtk.main_quit()
                return False
            partial.extend(chunk)
            while b'\n' in partial:
                end = partial.index(b'\n')
                pending.update(json.loads(partial[:end]))
                del partial[:end+1]
        except BlockingIOError:
            pass
        except OSError:
            Gtk.main_quit()
            return False
        if 'size' in pending:
            window.resize(*pending.pop('size'))
        if not busy and pending and view.get_title() == 'ready':
            busy = True
            js = 'window.updateCell(' + json.dumps(pending, separators=(',', ':')) + ');true'
            pending.clear()
            view.evaluate_javascript(js, -1, None, None, None, finished, None)
        return True

    GLib.timeout_add(90, tick)
    Gtk.main()
    pipe.close()


if __name__ == '__main__':
    main(*map(int, sys.argv[1:]))
