"""ObservationManager packet scheduling and differential-drive imitation control."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import torch as t
from isaaclab.managers import ObservationManager, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass

N = 4096
DT = 0.02
MODES = ["independent", "shared", "packed"]


def left(env):
    return env.x[:, :1]


def right(env):
    return env.x[:, 1:]


def both(env):
    return env.x


@configclass
class Pair(ObservationGroupCfg):
    a: ObservationTermCfg = ObservationTermCfg(func=left, delay_max_lag=2)
    b: ObservationTermCfg = ObservationTermCfg(func=right, delay_max_lag=2)


@configclass
class Packed(ObservationGroupCfg):
    pair: ObservationTermCfg = ObservationTermCfg(func=both, delay_max_lag=2)


def setup(mode, seed, hold=1.0):
    t.manual_seed(seed)
    env = SimpleNamespace(num_envs=N, device="cuda:0", sim=SimpleNamespace(is_playing=lambda: True),
                          x=t.zeros(N, 2, device="cuda"))
    cfg = Packed() if mode == "packed" else Pair()
    if mode == "shared":
        cfg.a.delay_group = cfg.b.delay_group = "wheel"
    if mode == "packed":
        cfg.pair.delay_hold_prob = hold
    else:
        cfg.a.delay_hold_prob = cfg.b.delay_hold_prob = hold
    manager = ObservationManager({"policy": cfg}, env)
    return env.x, manager


def read(manager):
    return manager.compute(update_history=True)["policy"]


def packet(mode, seed, graph=False, hold=1.0):
    x, m = setup(mode, seed, hold)
    if graph:
        for _ in range(6):
            read(m)
        g = t.cuda.CUDAGraph()
        with t.cuda.graph(g):
            out = read(m)
        m.reset()
    samples = []
    for i in range(128):
        if i == 64:
            m.reset(t.arange(0, N, 3, device="cuda"))
        x.fill_(i)
        if graph:
            g.replay()
        else:
            out = read(m)
        samples.append(out.clone())
    data = t.stack(samples)
    assert data[-1].min() >= 125
    assert data[64, ::3].eq(64).all()
    diff = data[:, :, 0] - data[:, :, 1]
    if mode != "independent":
        assert not diff.any()
    return data, float(diff.view(2, 64, N)[:, 4:].ne(0).float().mean())


def bench(mode):
    gc.collect()
    t.cuda.synchronize()
    start = t.cuda.memory_allocated()
    x, m = setup(mode, 42)
    for _ in range(64):
        read(m)
    t.cuda.synchronize()
    live = t.cuda.memory_allocated() - start
    t.cuda.reset_peak_memory_stats()
    a, b = [t.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(300):
        read(m)
    b.record()
    b.synchronize()
    return [a.elapsed_time(b) * 1000 / 300, live, t.cuda.max_memory_allocated() - start]


def train(mode, seed):
    # Wheel speeds in m/s, track width 0.4 m. Imitate yaw acceleration u = -6*w.
    x, m = setup(mode, seed)
    t.manual_seed(seed + 100)
    p, q = t.rand(2, N, device="cuda") * 6.2831853
    data = []
    for i in range(96):
        v = 0.8 + 0.5 * t.sin(p + 5 * i * DT)
        w = t.sin(q + 2 * i * DT)
        x[:, 0], x[:, 1] = v - 0.2 * w, v + 0.2 * w
        data.append(t.cat([read(m), w[:, None]], 1))
    data = t.cat(data[4:])
    net = t.nn.Sequential(t.nn.Linear(2, 32), t.nn.Tanh(), t.nn.Linear(32, 1)).cuda()
    opt = t.optim.Adam(net.parameters(), lr=0.012)
    for _ in range(350):
        batch = data[t.randint(len(data), (1024,), device="cuda")]
        loss = (net(batch[:, :2]).flatten() + 6 * batch[:, 2]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@t.no_grad()
def evaluate(net, mode, seed):
    x, m = setup(mode, seed + 1000)
    t.manual_seed(2000 + seed)
    p, q = t.rand(2, N, device="cuda") * 6.2831853
    w = t.sin(q)
    trace = []
    for i in range(160):
        v = 0.8 + 0.5 * t.sin(p + 5 * i * DT)
        x[:, 0], x[:, 1] = v - 0.2 * w, v + 0.2 * w
        u = net(read(m)).flatten()
        w = w + DT * (u - 0.5 * w + 0.4 * t.sin(q + 2 * i * DT))
        trace.append(w.square().mean())
    return float(t.stack(trace[40:]).mean().sqrt())


def run():
    results = dict(gpu=t.cuda.get_device_name(), torch=t.__version__, mismatch=[], benchmark=[], yaw_rms=[])
    for seed in range(5):
        packets = [packet(mode, seed) for mode in MODES]
        assert t.equal(packets[1][0], packets[2][0])
        results["mismatch"].append([r for _, r in packets])
    packet("shared", 13, graph=True, hold=0.5)
    print("Graph and packet checks passed", flush=True)
    for i in range(9):
        results["benchmark"].append({mode: bench(mode) for mode in MODES[i % 3:] + MODES[:i % 3]})
    for seed in range(5):
        row = {}
        for mode in MODES:
            net = train(mode, seed)
            row[mode] = [evaluate(net, test, seed) for test in ("packed", "independent")]
        print(seed, row, flush=True)
        results["yaw_rms"].append(row)
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        run()
