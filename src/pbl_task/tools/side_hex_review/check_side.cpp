// In-memory MoveIt checks for review.py. No ROS node, drivers or execution interface.
#include <moveit/planning_scene/planning_scene.h>
#include <urdf_parser/urdf_parser.h>
#include <algorithm>
#include <cmath>
#include <iostream>

int main(int argc, char** argv)
{
  if (argc != 3)
    return 2;
  auto urdf = urdf::parseURDFFile(argv[1]);
  auto srdf = std::make_shared<srdf::Model>();
  if (!urdf || !srdf->initFile(*urdf, argv[2]))
    return 2;
  auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
  planning_scene::PlanningScene scene(model);
  auto& state = scene.getCurrentStateNonConst();
  auto arm = model->getJointModelGroup("ur_manipulator");
  auto world = scene.getWorldNonConst();
  auto box = [&](std::string name, Eigen::Vector3d size, Eigen::Vector3d xyz, double yaw = 0.) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = xyz;
    pose.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    world->addToObject(name, std::make_shared<shapes::Box>(size.x(), size.y(), size.z()), pose);
  };
  // vertical_x340, isolated target, empty pallet. Full bounding box of the payload.
  box("profile", {1.198, .60, .03}, {.415, 0, -.030});
  box("left_profile", {1.198, .60, .03}, {.415, .600, -.030});
  box("mast", {.155, .090, .63}, {1.0925, 0, .240});
  box("pallet", {.300, .200, .04}, {.34, .4, .005});
  double x, y, yaw, length, diameter, height, offset, clearance;
  int count;
  if (!(std::cin >> x >> y >> yaw >> length >> diameter >> height >> offset >> clearance >> count)
      || count < 1)
    return 2;
  box("target", {length, diameter, height}, {x, y, -.015 + height/2}, yaw);
  const std::set<std::string> pads{"ag95_left_finger_pad", "ag95_right_finger_pad"};
  double min_gap = 1., max_error = 0.;
  for (int i = 0; i < count; ++i)
  {
    std::string phase;
    double angle;
    std::vector<double> q(6);
    if (!(std::cin >> phase >> angle))
      return 2;
    for (auto& v : q)
      if (!(std::cin >> v))
        return 2;
    state.setJointGroupPositions(arm, q);
    state.setVariablePosition("ag95_left_outer_knuckle_joint", angle);
    state.update();
    const auto& tcp = state.getGlobalLinkTransform("ag95_grasp_link");
    if (phase != "entry")
    {
      Eigen::Isometry3d goal = Eigen::Isometry3d::Identity();
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
          if (!(std::cin >> goal(r,c)))
            return 2;
      if ((tcp.matrix()-goal.matrix()).norm() > 1.e-5)
      {
        std::cout << phase << " FK mismatch";
        return 1;
      }
    }
    if (phase == "lift" && !state.hasAttachedBody("held"))
    {
      world->removeObject("target");
      Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
      pose.translation().x() = offset;
      state.attachBody("held", pose, {std::make_shared<shapes::Box>(height, diameter, length)},
                       {Eigen::Isometry3d::Identity()}, pads, "ag95_grasp_link");
      state.update();
    }
    // Minimum table clearance over every corner of each URDF tip collision box.
    for (const auto& pad : pads)
    {
      const auto* link = model->getLinkModel(pad);
      if (phase == "contact")
      {
        // In each B_A pad frame the lip plane is x=-10 mm, at |y|=22..30 mm.
        const Eigen::Vector3d center(x, y, -.015 + height/2);
        auto local = state.getGlobalLinkTransform(link).inverse() * center;
        max_error = std::max(max_error, std::abs(local.x() + diameter/2 + .010));
        if (max_error > .00012 || local.z() <= .0103 || local.z() >= .0503 ||
            length/2 - std::abs(local.y()) <= .022)
        {
          std::cout << "missed modeled lip contact";
          return 1;
        }
      }
      for (size_t j = 0; j < link->getShapes().size(); ++j)
      {
        const auto* shape = dynamic_cast<const shapes::Box*>(link->getShapes()[j].get());
        if (!shape)
          return 2;
        const auto& t = state.getCollisionBodyTransform(link, j);
        double gap = t.translation().z() + .015;
        for (int k = 0; k < 3; ++k)
          gap -= std::abs(t.linear()(2,k))*shape->size[k]/2;
        min_gap = std::min(min_gap, gap);
      }
    }
    collision_detection::CollisionRequest req;
    req.contacts = true;
    req.max_contacts = 40;
    collision_detection::CollisionResult res;
    scene.checkCollision(req, res, state);
    if (!state.satisfiesBounds() || min_gap < clearance)
    {
      std::cout << phase << " bounds=" << state.satisfiesBounds() << " min_tip_mm=" << min_gap*1000;
      return 1;
    }
    for (const auto& [pair, contacts] : res.contacts)
    {
      // At first touch the interpolated stroke model is accurate to 0.12 mm.
      bool intended = phase == "contact" && ((pads.count(pair.first) && pair.second == "target") ||
                                             (pads.count(pair.second) && pair.first == "target"));
      if (intended && std::all_of(contacts.begin(), contacts.end(), [](auto& c){return c.depth <= .00012;}))
        continue;
      std::cout << phase << " collision " << pair.first << "/" << pair.second;
      return 1;
    }
    if (res.collision && res.contacts.empty())
      return 1;
  }
  if (!state.hasAttachedBody("held"))
    return 2;
  std::cout << count << " states, min_tip_mm=" << min_gap*1000 << ", lip_error_mm=" << max_error*1000;
}
