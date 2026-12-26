# Robotics Notes

Small walking robots are a good test bed for FRIDAY: short commands, tight
feedback loops, and lots of sensor logs to search later.

## Servo check

- PWM frequency for hobby servos is usually 50 Hz.
- Calibrate the center pulse (often 1500 µs) before attaching horns.
- Power servos from a separate 5 V rail; never from the logic pin header.

## Odometry TODO

- [ ] Log wheel encoder ticks per second to `workspace/odometry.log`
- [ ] Compare dead-reckoning against the IMU heading every 5 seconds
- [ ] Add a FIXME note here once the gyro drift is measured

## Safe shutdown

Stop the gait, center the servos, then cut motor power. A falling robot is
more expensive than a slow one.
