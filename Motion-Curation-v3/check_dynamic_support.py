"""Planar centroidal regression tests with known time series. Requires NumPy.
x forward, z up. Planar moment is x*Fz - z*Fx. L is angular momentum per kg.
Uses central differences at interior samples. No estimates of contact or inertia.
"""
import numpy as np

G = 9.81
H = 0.8


def check(t, x, z, angular_momentum, mu=0.6, half_foot=0.1):
    dt = t[1] - t[0]
    assert np.allclose(np.diff(t), dt) and dt > 0
    ax = np.diff(x, n=2) / dt**2
    az = np.diff(z, n=2) / dt**2
    dl = (angular_momentum[2:] - angular_momentum[:-2]) / (2 * dt)
    normal = az + G
    loaded = normal > 1e-6
    shift = np.divide(dl - z[1:-1] * ax, normal,
                      out=np.full_like(ax, np.nan), where=loaded)
    p = x[1:-1] + shift
    ok = loaded & (np.abs(p) <= half_foot + 1e-8) & (np.abs(ax) <= mu * normal + 1e-8)
    static = np.abs(x[1:-1]) <= half_foot
    flight_ok = (np.abs(normal) < 1e-6) & (np.abs(ax) < 1e-6) & (np.abs(dl) < 1e-6)
    return static, ok, flight_ok, p


def main():
    for fps in (30, 60, 120):
        t = np.arange(-fps//10, fps//10+1, dtype=float) / fps
        zero = np.zeros_like(t)
        h = zero + H
        drift = np.cosh(t * np.sqrt(G / H))
        cases = [
            ("rear_static", zero-0.2, h, zero, False, False, False),
            ("rear_dynamic", -0.2*drift, h, zero, False, True, False),
            ("center_accel", 0.125*G*t*t, h, zero, True, False, False),
            ("angular_momentum", 0.125*G*t*t, h, 0.25*G*H*t, True, True, False),
            ("flight", zero, h-0.5*G*t*t, zero, True, False, True),
        ]
        for name,x,z,L,s_expected,d_expected,f_expected in cases:
            s,d,f,p = check(t,x,z,L)
            assert np.all(s==s_expected) and np.all(d==d_expected) and np.all(f==f_expected)
            if name=="rear_dynamic":
                assert np.max(np.abs(p)) < 0.0003
            p0 = p[len(p)//2]
            print(f"{fps} Hz {name:18} projection_inside={s.all()} loaded_feasible={d.all()} "
                  f"flight_feasible={f.all()} midpoint_CoP_m={p0:.6f}")
        # No ground reaction when no contacts exist. A static hover fails that test.
        assert not check(t,zero,h,zero)[2].any()
        # Same horizontal trajectory and angular momentum, less available friction.
        assert not check(t,0.125*G*t*t,h,0.25*G*H*t,mu=0.1)[1].any()


if __name__ == "__main__":
    main()
