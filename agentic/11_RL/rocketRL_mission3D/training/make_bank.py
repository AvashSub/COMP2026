"""Bank of real parking-orbit states: where the launch network leaves the
rocket at the end of its 200 s window (planet A frame, planet-only gravity)."""
import sys; sys.path.insert(0, '.')
import numpy as np, rocket_orbit as O, es_orbit as E
import world as W
f = sys.argv[1]; out = sys.argv[2]; tank = float(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
par = O.OrbitParams(); par.m_fuel0 = tank; par.fuel0 = (tank - 30.0, tank)
th = np.load(f)['best']
s = O.reset(n, np.random.default_rng(123), par)
o = O.rollout(E.single_policy(th), s, par)
ok = o['orbit']
st = o['state']
print(f"orbit {ok.mean()*100:.1f}%  fuel used {o['fuel_used'].mean():.0f} kg  left {st.mf[ok].mean():.0f} kg")
np.savez(out, r=st.r[ok], v=st.v[ok], q=st.q[ok], w=st.w[ok], mf=st.mf[ok])
