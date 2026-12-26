"""PPO start policy for the G1 sprint start (way A of phase 1b). GPU, Windows Python of the mjlab installation; writes only below data/raw/g1_ppo.   train_g1_ppo.py <iterations> [envs]
Mjlab-Velocity-Flat-Unitree-G1 with: forward commands only, 4-s episodes from standing, start joints +-0.02 rad, target delay of 1..3 physics steps, no pushes,
a dense reward for forward speed up to the command and a penalty on joint speeds above 90 % of the motor rating. Everything else as shipped.
First try without the dense reward and with an early command curriculum: the policy learned to stand still (data/raw/g1_ppo_try1_stands_still)."""
import os, sys
from dataclasses import asdict, replace
from pathlib import Path
os.environ.update(WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES="0"); sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent.parent / "data/raw/g1_ppo"; TASK = "Mjlab-Velocity-Flat-Unitree-G1"

def forward(env):
    d = env.scene["robot"].data; return d.root_link_lin_vel_b[:, 0].clamp(-1., 10.).minimum(env.command_manager.get_command("twist")[:, 0])
def overspeed(env):
    import torch
    a = env.scene["robot"]
    if not hasattr(env, "_vlim"):
        T = (("ankle|waist_(roll|pitch)|elbow|shoulder|wrist_roll", 37.), ("hip_(pitch|yaw)|waist_yaw", 32.), ("hip_roll|knee", 20.), ("wrist_(pitch|yaw)", 22.)); import re
        env._vlim = torch.tensor([next(v for p, v in T if re.search(p, n)) for n in a.joint_names], device=env.device)
    return (a.data.joint_vel.abs() / env._vlim - .9).clamp(min=0.).sum(1)
def config(envs, it):
    import mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    e, a = load_env_cfg(TASK), load_rl_cfg(TASK); e.scene.num_envs = envs; e.episode_length_s = 4.; e.seed = a.seed = 1
    c = e.commands["twist"]; c.rel_standing_envs = 0.; c.rel_heading_envs = 1.; c.rel_forward_envs = 0.; c.resampling_time_range = (4., 4.); c.ranges.lin_vel_x = (1., 3.); c.ranges.lin_vel_y = (0., 0.); c.ranges.heading = (0., 0.); c.debug_vis = False
    e.curriculum.pop("command_vel"); from mjlab.managers.reward_manager import RewardTermCfg
    e.rewards["forward"] = RewardTermCfg(func=forward, weight=2.); e.rewards["overspeed"] = RewardTermCfg(func=overspeed, weight=-5.); e.rewards["track_linear_velocity"].params["std"] = 1.
    e.events.pop("push_robot"); e.events["reset_base"].params["pose_range"] = dict(x=(-.5, .5), y=(-.5, .5), z=(0., .01), yaw=(-.035, .035)); e.events["reset_robot_joints"].params["position_range"] = (-.02, .02)
    r = e.scene.entities["robot"]; r.articulation = replace(r.articulation, actuators=tuple(replace(x, delay_min_lag=1, delay_max_lag=3, delay_update_period=4) for x in r.articulation.actuators))
    a.max_iterations = it; a.logger = "tensorboard"; a.upload_model = False; a.save_interval = 100; return e, a
if __name__ == "__main__":
    it = int(sys.argv[1]); envs = int(sys.argv[2]) if len(sys.argv) > 2 else 4096; OUT.mkdir(parents=True, exist_ok=True); os.chdir(OUT)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_runner_cls
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends
    configure_torch_backends(); e, a = config(envs, it); dump_yaml(OUT / "env.yaml", asdict(e)); dump_yaml(OUT / "agent.yaml", asdict(a))
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=e, device="cuda:0"), clip_actions=a.clip_actions); r = load_runner_cls(TASK)(env, asdict(a), str(OUT), "cuda:0"); r.learn(num_learning_iterations=it, init_at_random_ep_len=True); env.close()
