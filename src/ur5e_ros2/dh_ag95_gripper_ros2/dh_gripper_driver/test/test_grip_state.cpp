#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <dh_gripper_driver/default_serial.hpp>
#include <dh_gripper_driver/default_driver.hpp>
#include <dh_gripper_driver/driver_exception.hpp>

namespace dh_gripper_driver
{
namespace
{
using Frame = std::vector<uint8_t>;

// Recorded-format RTU packets. No connection to a serial device.
class TestSerial final : public DefaultSerial
{
public:
  void open() override { FAIL() << "Unexpected serial open"; }
  void write(const Frame& data) override { request = data; }
  Frame read(size_t size) override
  {
    EXPECT_EQ(size, 7u);
    if (request == Frame{1, 3, 2, 0, 0, 1, 0x85, 0xb2})
      return {1, 3, 2, 0, 1, 0x79, 0x84};
    if (request == Frame{1, 3, 2, 2, 0, 1, 0x24, 0x72})
      return {1, 3, 2, 2, 214, 0x38, 0xba};
    EXPECT_EQ(request, (Frame{1, 3, 2, 1, 0, 1, 0xd4, 0x72}));
    return state;
  }
  Frame request;
  Frame state{1, 3, 2, 0, 2, 0x39, 0x85};
};

TEST(AG95, ReadsPositionAndDistinguishesCaughtFromDropped)
{
  auto serial = std::make_unique<TestSerial>();
  auto* link = serial.get();
  DefaultDriver driver(std::move(serial));
  driver.set_slave_address(1);
  EXPECT_EQ(driver.get_gripper_position(), 726u);  // 68.97 mm
  EXPECT_EQ(driver.get_grip_state(), 2u);
  link->state = {1, 3, 2, 0, 3, 0xf8, 0x45};
  EXPECT_EQ(driver.get_grip_state(), 3u);
}

TEST(AG95, RejectsCorruptedTruncatedAndUnknownReports)
{
  auto serial = std::make_unique<TestSerial>();
  auto* link = serial.get();
  DefaultDriver driver(std::move(serial));
  driver.set_slave_address(1);
  ASSERT_EQ(driver.get_gripper_position(), 726u);
  link->state.back() ^= 1;
  EXPECT_THROW(driver.get_grip_state(), DriverException);
  link->state.clear();
  EXPECT_THROW(driver.get_grip_state(), DriverException);
  link->state = {1, 3, 2, 0, 4, 0xb9, 0x87};
  EXPECT_THROW(driver.get_grip_state(), DriverException);
}
}  // namespace
}  // namespace dh_gripper_driver
