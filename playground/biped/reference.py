"""Gait table lookup (sim/gait_grid.npz): nearest gait for the command, linear interpolation in phase.

Tabulated at 64 phase samples per stride instead of the Duck's degree-15 polynomial fits (research report: tabulate and
interpolate). Commands are snapped to the nearest (vx, wz) gait label, as the Duck does."""
import numpy as np
import jax.numpy as jp


class GaitTable:
    def __init__(self, path):
        g = np.load(path)
        lab = g["label_vel"]                               # (nx, ny, nth, 3)
        self.vxs = jp.array(lab[:, 0, 0, 0])
        self.wzs = jp.array(lab[0, 0, :, 2])
        self.period = float(g["period"])
        sl = lambda k: jp.array(g[k][:, 0])               # one sideways value (0)
        self.joint_pos, self.joint_vel = sl("joint_pos"), sl("joint_vel")
        self.base_pose, self.linvel_h = sl("base_pose"), sl("base_linvel_heading")
        self.angvel, self.contacts = sl("base_angvel"), sl("contacts")
        self.n = self.joint_pos.shape[-2]
        self.keep = np.asarray(g["keep"][:, 0])

    @staticmethod
    def _bracket(grid, x):
        x = jp.clip(x, grid[0], grid[-1])
        i = jp.clip(jp.searchsorted(grid, x) - 1, 0, grid.shape[0] - 2)
        w = (x - grid[i]) / (grid[i + 1] - grid[i])
        return i, w

    def frame(self, cmd, phase):
        """Reference at command cmd = (vx, vy, wz) and phase in [0, 1), blended between neighbouring gaits."""
        ix, wx = self._bracket(self.vxs, cmd[0])
        it, wt = self._bracket(self.wzs, cmd[2])
        u = (phase % 1.0) * self.n
        i0 = jp.floor(u).astype(jp.int32) % self.n
        i1 = (i0 + 1) % self.n
        a = u - jp.floor(u)

        def get(t):
            def at(x, y):
                return (1 - a) * t[x, y, i0] + a * t[x, y, i1]
            return ((1 - wx) * (1 - wt) * at(ix, it) + wx * (1 - wt) * at(ix + 1, it)
                    + (1 - wx) * wt * at(ix, it + 1) + wx * wt * at(ix + 1, it + 1))
        quat = get(self.base_pose)[3:7]
        cont = get(self.contacts)
        return dict(joint_pos=get(self.joint_pos), joint_vel=get(self.joint_vel), base_z=get(self.base_pose)[2],
                    base_quat=quat / jp.linalg.norm(quat), linvel_h=get(self.linvel_h), angvel=get(self.angvel),
                    contacts=(cont > 0.5).astype(jp.float32))
