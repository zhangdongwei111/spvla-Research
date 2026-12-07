"""
    # run:
    export HF_ENDPOINT=https://hf-mirror.com
"""

import os
import sys

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
from PIL import Image

import draccus
import numpy as np
import tqdm
from libero.libero import benchmark

import wandb
import matplotlib.pyplot as plt
import traceback

import stat
MY_PYTHONPATH = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, MY_PYTHONPATH)
sys.path.append("../..")

# Append current directory so that interpreter can find experiments.robot
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)

@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    # Change the pretrained_checkpoint, cuda_device
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = "/home/yli/storage_net/yli_data/openvla/checkpoint/libero-spatial"
    cuda_device = 0

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    #################################################################################################################
    # LIBERO environment-specific parameters
    # Change the task information
    #################################################################################################################
    task_suite_name: str = "libero_spatial"          # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    #################################################################################################################
    # Utils
    #################################################################################################################      
    run_id_note: Optional[str] = None                # Extra note to add in run ID for logging
    local_log_dir: str = "./experiments/logs"        # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_project: str = "YOUR_WANDB_PROJECT"        # Name of W&B project to log to (use default!)
    wandb_entity: str = "YOUR_WANDB_ENTITY"          # Name of entity to log under

    seed: int = 7                                    # Random Seed (for reproducibility)

@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> None:
    assert cfg.pretrained_checkpoint is not None, "cfg.pretrained_checkpoint must not be None!"
    if "image_aug" in cfg.pretrained_checkpoint:
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"
    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # [OpenVLA] Set action un-normalization key
    cfg.unnorm_key = cfg.task_suite_name

    # Load model
    model = get_model(cfg)


    # [OpenVLA] Check action un-normalization key
    if cfg.model_family == "openvla":
        if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
            cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"

        assert cfg.unnorm_key in model.norm_stats, (
            f"Action un-norm key {cfg.unnorm_key} not found in VLA norm_stats!"
        )

    # [OpenVLA] Get Hugging Face processor
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)

    # Initialize local logging
    run_id = f"EVAL-{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"

    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"

    os.makedirs(cfg.local_log_dir, exist_ok=True)

    local_log_filepath = os.path.join(
        cfg.local_log_dir, run_id + ".txt"
    )

    log_file = open(local_log_filepath, "w")

    print(f"Logging to local log file: {local_log_filepath}")




    # Initialize Weights & Biases logging as well
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    log_file.write(f"Task suite: {cfg.task_suite_name}\n")

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    
    print("nums test tasks:", num_tasks_in_suite)
    total_times, total_steps = [], []
    cfg.total_move = []
    total_actions_buffer = []
    
    # Set the hyper para for different env
    if cfg.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
        cfg.z_xy_rate_skip = 0.4
        cfg.z_max_skip = 0.3
        cfg.z_thre_prune = 0.5
        cfg.z_min_prune = 0.9
        cfg.step_skip = 1

    elif cfg.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
        cfg.z_xy_rate_skip = 0.6
        cfg.z_max_skip = 0.5
        cfg.z_thre_prune = 0.5
        cfg.z_min_prune = 0.9
        cfg.step_skip = 2

    elif cfg.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
        cfg.z_xy_rate_skip = 1.2
        cfg.z_max_skip = 0.3
        cfg.z_thre_prune = 0.3
        cfg.z_min_prune = 0.7
        cfg.step_skip = 2

    elif cfg.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
        cfg.z_xy_rate_skip = 1
        cfg.z_max_skip = 0.3
        cfg.z_thre_prune = 0.3
        cfg.z_min_prune = 0.85
        cfg.step_skip = 2
    
    # Start evaluation
    total_episodes, total_successes = 0, 0
    total_skip_rate = 0
    total_prune_rate = 0
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        task = task_suite.get_task(task_id)
        cfg.task_id = task_id

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256)

        # Start episodes
        task_episodes, task_successes = 0, 0
        task_skip_rate_one_episode = 0
        episode_success = 0
        
        episode_prune_rate = 0
        for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
        
            cfg.task_description = task_description
            # print("----------------------------------------------------------------")
            print(task_id)
            print(task_description)
            
            cfg.task_skip = 0
            #######################################################################################################
            # Reset environment
            env.reset()
            # Initialize compressor
            model.compressor_init()
            cfg.single_move=[]
            #######################################################################################################
            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []
            actions_buffer = []

            print(f"Starting episode {task_episodes+1}...")
            log_file.write(f"Starting episode {task_episodes+1}...\n")

            start_time = time.time()
            task_prune_rate_one_task = 0
            while t < max_steps + cfg.num_steps_wait:
                try:
                    cfg.t_step = t
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < cfg.num_steps_wait:
                        obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                        t += 1
                        continue

                    # Get preprocessed image
                    img = get_libero_image(obs, resize_size)

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    # Prepare observations dict
                    # Note: OpenVLA does not take proprio state as input
                    observation = {
                        "full_image": img,
                        "state": np.concatenate(
                            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                        ),
                    }

                    action = get_action(
                        cfg,
                        model,
                        observation,
                        task_description,
                        processor=processor,
                    )  
                    
                    task_prune_rate_one_task += cfg.token_prune_rate_one_step
                    

                    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
                    action = normalize_gripper_action(action, binarize=True)
                    actions_buffer.append(action)

                    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
                    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
                    if cfg.model_family == "openvla":
                        action = invert_gripper_action(action)

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())

                    if done:

                        end_time = time.time()
                        run_time = end_time - start_time
                        total_times.append(run_time)
                        total_steps.append(t)

                        task_successes += 1
                        total_successes += 1
                        episode_success += 1

                        total_actions_buffer.append(actions_buffer)

                        task_prune_rate_one_task /= (t-cfg.num_steps_wait)
                        episode_prune_rate += task_prune_rate_one_task
                        total_prune_rate += (task_prune_rate_one_task*100)

                        total_skip_rate += (cfg.task_skip *100 / t )
                        task_skip_rate_one_episode += cfg.task_skip * 100 / (t-cfg.num_steps_wait)
                       
                        print("Task execution successful")
                        print("Steps in this task:", t)
                        print("Execution frequency:", np.round(t / run_time, 2), "Hz")
                        print("Skipped steps:", model.total_skip_step)

                        if cfg.use_wandb:
                            wandb.log({"execution_frequency": t / run_time})

                        break

                    t += 1

                except Exception as e:
                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\n")
                    # Print stack trace information
                    print("Stack trace:")
                    traceback.print_exc()
                    log_file.write("Stack trace:\n")
                    log_file.write(traceback.format_exc())

                    break
            

            else:
                ########################################################################################

                end_time = time.time()
                run_time = end_time - start_time
                total_times.append(run_time)
                total_steps.append(t)

                total_actions_buffer.append(actions_buffer)

                task_prune_rate_one_task /= (t-cfg.num_steps_wait)
                episode_prune_rate += task_prune_rate_one_task
                total_prune_rate += (task_prune_rate_one_task*100)
                
                total_skip_rate += (cfg.task_skip *100 / t)
                task_skip_rate_one_episode += cfg.task_skip * 100 / t
                print("Task failed, steps in this task:", t)
                print("Steps in this task:", t)
                print("Execution frequency:", np.round(t / run_time, 2), "Hz")
                print("Skipped steps:", model.total_skip_step)

                if cfg.use_wandb:
                    wandb.log({"execution_frequency": t / run_time})
                
                ########################################################################################

            task_episodes += 1
            total_episodes += 1

            # Log current results
            if cfg.use_wandb:
                wandb.log({"cumulative_success_rate": total_successes / total_episodes})

            print(f"Success: {done}")
            print(f"# episodes completed so far: {total_episodes}")
            print(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            log_file.write(f"Success: {done}\n")
            log_file.write(f"# episodes completed so far: {total_episodes}\n")
            log_file.write(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n")
            log_file.flush()
            
            total_skip_rate_cum = total_skip_rate 
            total_prune_rate_cum = total_prune_rate
            print("cumulative skip rate:", total_skip_rate_cum / total_episodes)
            print("cumulative prune rate:", total_prune_rate_cum / total_episodes)
            print("cumulative success rate:", total_successes / total_episodes)
            print(f"# episodes completed so far: {total_episodes}")

        # Log final results
        print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
        log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
        log_file.flush()
        if cfg.use_wandb:
            wandb.log(
                {
                    f"success_rate/{task_description}": float(task_successes) / float(task_episodes),
                    f"num_episodes/{task_description}": task_episodes,
                }
            )

    # Save local log file
    log_file.close()

    # Push total metrics and local log file to wandb
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": float(total_successes) / float(total_episodes),
                "num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)

    env.close()
    
    return total_times, total_steps, cfg.total_move, total_actions_buffer


if __name__ == "__main__":
    # System settings
    # export HF_ENDPOINT=https://hf-mirror.com
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    # os.environ["TOKENIZERS_PARALLELISM"] = "false"

    total_times, total_steps, total_move, total_actions_buffer = eval_libero()

    print("Execution completed")
    cfg = GenerateConfig()
    print("Current task being executed:", cfg.task_suite_name)
    print("Total execution time: {}s".format(np.round(np.sum(total_times), 2)))
    print("Average frequency:", np.round(np.sum(total_steps) / np.sum(total_times), 2), "Hz")

