// Check the two Cartesian moves after grasping on a private MoveIt scene.
// No world updates, trajectory execution or controller requests.
#include <algorithm>
#include <cmath>
#include <moveit/move_group/move_group_capability.h>
#include <moveit/moveit_cpp/moveit_cpp.h>
#include <moveit/robot_state/cartesian_interpolator.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <pbl_interfaces/srv/preview_lift.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace pbl
{
using Service = pbl_interfaces::srv::PreviewLift;
using Reply = Service::Response;
using State = moveit::core::RobotState;
constexpr char ARM[] = "ur_manipulator";
constexpr char TCP[] = "ag95_grasp_link";

class LiftPreview : public move_group::MoveGroupCapability
{
public:
  LiftPreview() : MoveGroupCapability("LiftPreview") {}

  void initialize() override
  {
    service_ = context_->moveit_cpp_->getNode()->create_service<Service>(
        "/pbl/preview_lift", [this](Service::Request::SharedPtr req, Reply::SharedPtr res) {
          try
          {
            preview(*req, *res);
          }
          catch (const std::exception& e)
          {
            res->status = Reply::ERROR;
            res->reason = e.what();
          }
        });
  }

private:
  rclcpp::Service<Service>::SharedPtr service_;

  void preview(const Service::Request& req, Reply& res)
  {
    planning_scene_monitor::LockedPlanningSceneRO live(context_->planning_scene_monitor_);
    auto scene = live->diff();
    State& state = scene->getCurrentStateNonConst();
    const auto* group = state.getJointModelGroup(ARM);
    const auto* link = state.getLinkModel(TCP);
    std::vector<const moveit::core::AttachedBody*> attached;
    state.getAttachedBodies(attached);
    if (!attached.empty() || !group || !link || scene->getPlanningFrame() != "world")
      throw std::runtime_error("unexpected lift scene or attached object");
    auto names = group->getActiveJointModelNames();
    names.push_back("ag95_left_outer_knuckle_joint");
    if (req.closed.name != names || req.closed.position.size() != names.size() ||
        !std::all_of(req.closed.position.begin(), req.closed.position.end(), [](double x) { return std::isfinite(x); }) ||
        !(req.speed > 0 && req.speed <= 1) || req.payload.link_name != TCP ||
        req.payload.object.primitives.size() != 1 || req.payload.object.primitive_poses.size() != 1)
      throw std::runtime_error("invalid lift preview input");
    if (!scene->getWorldNonConst()->removeObject(req.source_id))
      throw std::runtime_error("missing lift source: " + req.source_id);
    state.setVariablePositions(names, req.closed.position);

    // Match the real close, 5 mm separation and subsequent attachment.
    auto valid = [&](State* s, const moveit::core::JointModelGroup* g, const double* q) {
      if (q)
        s->setJointGroupPositions(g, q);
      s->update();
      if (!s->satisfiesBounds(group))
      {
        res.reason = "joint limits";
        return false;
      }
      collision_detection::CollisionRequest check;
      check.contacts = true;
      collision_detection::CollisionResult result;
      scene->checkCollision(check, result, *s);
      if (!result.contacts.empty())
      {
        const auto& pair = result.contacts.begin()->first;
        res.reason = "collision " + pair.first + " / " + pair.second;
      }
      return !result.collision;
    };
    auto segment = [&](const geometry_msgs::msg::Pose& pose, auto& output) {
      Eigen::Isometry3d goal = Eigen::Isometry3d::Identity();
      const auto& r = pose.orientation;
      goal.linear() = Eigen::Quaterniond(r.w, r.x, r.y, r.z).toRotationMatrix();
      goal.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
      if (!goal.matrix().allFinite())
        throw std::runtime_error("invalid lift pose");
      if (!valid(&state, group, nullptr))
        return false;
      std::vector<moveit::core::RobotStatePtr> path;
      const double fraction = moveit::core::CartesianInterpolator::computeCartesianPath(
          &state, group, path, link, goal, true, moveit::core::MaxEEFStep(0.005),
          moveit::core::JumpThreshold(0.5, 0.0), valid);
      if (fraction < 0.999 || path.size() < 2)
      {
        if (res.reason.empty())
          res.reason = "Cartesian path " + std::to_string(100 * fraction) + "%";
        return false;
      }
      robot_trajectory::RobotTrajectory trajectory(scene->getRobotModel(), group);
      for (const auto& point : path)
        trajectory.addSuffixWayPoint(*point, 0.);
      if (!trajectory_processing::IterativeParabolicTimeParameterization().computeTimeStamps(
              trajectory, req.speed, req.speed) || trajectory.getDuration() > 30.)
      {
        res.reason = "invalid timing or duration over 30 s";
        return false;
      }
      moveit_msgs::msg::RobotTrajectory msg;
      trajectory.getRobotTrajectoryMsg(msg);
      output = std::move(msg.joint_trajectory);
      state = *path.back();
      state.update();
      return true;
    };
    if (!segment(req.separation, res.separation))
    {
      res.status = Reply::BLOCKED;
      res.reason = "break contact: " + res.reason;
      return;
    }
    if (!scene->processAttachedCollisionObjectMsg(req.payload) || !state.hasAttachedBody(req.payload.object.id))
      throw std::runtime_error("lift attachment failed");
    res.reason.clear();
    if (!segment(req.lift, res.lift))
    {
      res.status = Reply::BLOCKED;
      res.reason = "lift: " + res.reason;
      return;
    }
    res.status = Reply::OK;
  }
};
}  // namespace pbl

PLUGINLIB_EXPORT_CLASS(pbl::LiftPreview, move_group::MoveGroupCapability)
