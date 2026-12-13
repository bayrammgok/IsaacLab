# Encoder packet delay study

Use Isaac Lab revision 5a497611bd7bb2ec752802f32d0937223212e103 in an environment where isaaclab.managers imports successfully. With CUDA PyTorch, Warp, NumPy and Matplotlib available, run from this directory:

    python study.py
    python figure.py

The manager runs on a minimal environment double. No simulator, hardware or training framework is required. Tested on Windows with Python 3.12, PyTorch 2.15.0+cu132, Warp 1.20.1 and an RTX 5060.

- Columns are independent, shared and packed. Integer lags are uniform from 0 through 2 and held until reset. The schematic illustrates one possible pair of draws. The table uses 5 seeds, 4096 environments and 128 updates each, resetting every third environment halfway and omitting four steps at each boundary. Packed and shared sample indices must match exactly. A separate CUDA graph replay checks the shared case with hold probability 0.5.
- Each benchmark row rotates execution order. Values are CUDA event microseconds per eager manager update including launch gaps, live and peak allocated bytes above the pre-setup baseline including input. 64 warmups and 300 updates per mode, nine rounds. These are allocator counters, not total VRAM or simulator timings. Packed reads one existing two-column tensor.
- Yaw RMS columns are evaluation with one packed packet and with independent channels, in rad/s. Each seed trains three 32-unit tanh policies with 350 Adam updates on identical synthetic reference motions. At 50 Hz, two wheel speeds encode forward velocity plus or minus 0.2 times yaw rate. The teacher requests yaw acceleration equal to minus six times current yaw rate. Evaluation uses fresh phases and lags, a damped yaw integrator with external disturbance and zero yaw target. RMS pools 4096 trajectories over the final 120 of 160 steps per seed. This illustrates a timing assumption in imitation learning, not a claim about general policy performance.
