// EnergyMeter: a simulated electrical draw per robot.
//
//   P = P_base + (Σ_wheels |τ·ω| + C_rr·m·g·|v|) / η
//
// * Σ|τ·ω|: torque each wheel joint transmits times its angular velocity
//   (no regeneration).
// * C_rr·m·g·|v|: modelled rolling resistance (Gazebo has none). m from the
//   link inertials, |v| from the world pose.
// * P_base and η: datasheet constants from configs/fleet/<robot>.yaml `meter:`.
//
// World-level, one <robot> block per fleet member; models are found by name
// once spawned. Publishes on gz transport, per robot:
//   /model/<id>/energy_meter/energy_wh   gz.msgs.Double  cumulative, never reset
//   /model/<id>/energy_meter/mech_wh     gz.msgs.Double  cumulative Σ|τω|/η part
//   /model/<id>/energy_meter/power_w     gz.msgs.Double  instantaneous P
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <gz/msgs/double.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/World.hh>
#include <gz/sim/components/Inertial.hh>
#include <gz/sim/components/JointType.hh>
#include <gz/transport/Node.hh>
#include <sdf/Joint.hh>

namespace mrexp
{
namespace
{
constexpr double kGravity = 9.80665;

struct Meter
{
  std::string id;
  std::string model_name;
  double base_power_w{0.0};
  double efficiency{1.0};
  double rolling_coef{0.0};

  gz::sim::Entity model{gz::sim::kNullEntity};
  std::vector<gz::sim::Joint> wheels;
  double mass_kg{0.0};
  bool have_pose{false};
  double x{0.0}, y{0.0};

  double energy_j{0.0};
  double mech_j{0.0};
  double power_w{0.0};

  gz::transport::Node::Publisher pub_energy, pub_mech, pub_power;
};

void collectModels(const gz::sim::Model &m, gz::sim::EntityComponentManager &ecm,
                   std::vector<gz::sim::Model> &out)
{
  out.push_back(m);
  for (auto e : m.Models(ecm))
    collectModels(gz::sim::Model(e), ecm, out);
}
}  // namespace

class EnergyMeter : public gz::sim::System,
                    public gz::sim::ISystemConfigure,
                    public gz::sim::ISystemPreUpdate,
                    public gz::sim::ISystemPostUpdate
{
public:
  void Configure(const gz::sim::Entity &entity,
                 const std::shared_ptr<const sdf::Element> &sdf,
                 gz::sim::EntityComponentManager &, gz::sim::EventManager &) override
  {
    world_ = entity;
    auto elem = sdf->Clone();
    if (elem->HasElement("publish_rate"))
      period_s_ = 1.0 / std::max(0.1, elem->Get<double>("publish_rate"));
    for (auto r = elem->FindElement("robot"); r; r = r->GetNextElement("robot")) {
      Meter m;
      m.id = r->Get<std::string>("id");
      m.model_name = r->Get<std::string>("model");
      m.base_power_w = r->Get<double>("base_power");
      m.efficiency = r->Get<double>("efficiency");
      m.rolling_coef = r->Get<double>("rolling_coef");
      if (m.id.empty() || m.model_name.empty() || m.efficiency <= 0.0) {
        gzerr << "[EnergyMeter] <robot> needs id, model and efficiency > 0; skipped\n";
        continue;
      }
      const std::string base = "/model/" + m.id + "/energy_meter/";
      m.pub_energy = node_.Advertise<gz::msgs::Double>(base + "energy_wh");
      m.pub_mech = node_.Advertise<gz::msgs::Double>(base + "mech_wh");
      m.pub_power = node_.Advertise<gz::msgs::Double>(base + "power_w");
      gzmsg << "[EnergyMeter] " << m.id << " -> model '" << m.model_name
            << "': P_base=" << m.base_power_w << " W, eta=" << m.efficiency
            << ", C_rr=" << m.rolling_coef << "\n";
      meters_.push_back(std::move(m));
    }
  }

  void PreUpdate(const gz::sim::UpdateInfo &, gz::sim::EntityComponentManager &ecm) override
  {
    for (auto &m : meters_) {
      if (m.model != gz::sim::kNullEntity)
        continue;
      gz::sim::World w(world_);
      auto e = w.ModelByName(ecm, m.model_name);
      if (e == gz::sim::kNullEntity)
        continue;
      std::vector<gz::sim::Model> models;
      collectModels(gz::sim::Model(e), ecm, models);
      double mass = 0.0;
      std::vector<gz::sim::Joint> wheels;
      std::string names;
      for (auto &mod : models) {
        for (auto le : mod.Links(ecm)) {
          if (auto in = ecm.Component<gz::sim::components::Inertial>(le))
            mass += in->Data().MassMatrix().Mass();
        }
        for (auto je : mod.Joints(ecm)) {
          gz::sim::Joint j(je);
          const auto name = j.Name(ecm).value_or("");
          const auto type = j.Type(ecm).value_or(sdf::JointType::INVALID);
          // "wheel" and spinning; the Create 3's wheel_drop_* are prismatic.
          if (name.find("wheel") == std::string::npos)
            continue;
          if (type != sdf::JointType::REVOLUTE && type != sdf::JointType::CONTINUOUS)
            continue;
          j.EnableTransmittedWrenchCheck(ecm, true);
          j.EnableVelocityCheck(ecm, true);
          wheels.push_back(j);
          names += " " + name;
        }
      }
      if (wheels.empty()) {
        // Joints arrive with the model, so no wheel joints means misconfigured.
        gzerr << "[EnergyMeter] " << m.id << ": model '" << m.model_name
              << "' has no revolute *wheel* joints; not metering it\n";
        m.model = e;
        continue;
      }
      m.model = e;
      m.wheels = std::move(wheels);
      m.mass_kg = mass;
      gzmsg << "[EnergyMeter] " << m.id << ": mass " << mass << " kg, wheels" << names << "\n";
    }
  }

  void PostUpdate(const gz::sim::UpdateInfo &info,
                  const gz::sim::EntityComponentManager &ecm) override
  {
    if (info.paused)
      return;
    const double dt = std::chrono::duration<double>(info.dt).count();
    const double t = std::chrono::duration<double>(info.simTime).count();
    if (dt <= 0.0)
      return;
    for (auto &m : meters_) {
      if (m.wheels.empty())
        continue;
      double mech = 0.0;
      for (auto &j : m.wheels) {
        auto vel = j.Velocity(ecm);
        auto wr = j.TransmittedWrench(ecm);
        auto ax = j.Axis(ecm);
        if (!vel || vel->empty() || !wr || wr->empty() || !ax || ax->empty())
          continue;
        const auto &tq = (*wr)[0].torque();
        const auto a = (*ax)[0].Xyz().Normalized();
        const double tau = tq.x() * a.X() + tq.y() * a.Y() + tq.z() * a.Z();
        mech += std::abs(tau * (*vel)[0]);
      }
      const auto pose = gz::sim::worldPose(m.model, ecm);
      double v = 0.0;
      if (m.have_pose)
        v = std::hypot(pose.Pos().X() - m.x, pose.Pos().Y() - m.y) / dt;
      m.x = pose.Pos().X();
      m.y = pose.Pos().Y();
      m.have_pose = true;
      const double roll = m.rolling_coef * m.mass_kg * kGravity * v;
      m.power_w = m.base_power_w + (mech + roll) / m.efficiency;
      m.energy_j += m.power_w * dt;
      m.mech_j += mech / m.efficiency * dt;
    }
    if (t + 1e-9 < next_pub_)
      return;
    next_pub_ = t + period_s_;
    for (auto &m : meters_) {
      if (m.wheels.empty())
        continue;
      gz::msgs::Double d;
      d.set_data(m.energy_j / 3600.0);
      m.pub_energy.Publish(d);
      d.set_data(m.mech_j / 3600.0);
      m.pub_mech.Publish(d);
      d.set_data(m.power_w);
      m.pub_power.Publish(d);
    }
  }

private:
  gz::sim::Entity world_{gz::sim::kNullEntity};
  std::vector<Meter> meters_;
  gz::transport::Node node_;
  double period_s_{0.1};
  double next_pub_{0.0};
};
}  // namespace mrexp

GZ_ADD_PLUGIN(mrexp::EnergyMeter, gz::sim::System, gz::sim::ISystemConfigure,
              gz::sim::ISystemPreUpdate, gz::sim::ISystemPostUpdate)
