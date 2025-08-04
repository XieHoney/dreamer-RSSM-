import argparse
import os
import torch
import numpy as np
from dreamerv2.utils.dmc_wrapper import DMCWrapper
from dreamerv2.training.config import DMCConfig
from dreamerv2.training.evaluator import Evaluator

def main(args):
    print(args)
    domain_name = args.domain
    task_name = args.task
    exp_id = f"{domain_name}_{task_name}"
    
    if torch.cuda.is_available() and args.device == 'cuda':
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print('using:', device)  
    
    result_dir = os.path.join('results', exp_id)
    model_dir = os.path.join(result_dir, 'models')                           

    # 创建环境
    env = DMCWrapper(domain_name, task_name, action_repeat=args.action_repeat)
    obs_shape = env.observation_space.shape
    action_size = env.action_space.shape[0]
    obs_dtype = np.float32
    action_dtype = np.float32

    config = DMCConfig(
        domain_name=domain_name,
        task_name=task_name,
        obs_shape=obs_shape,
        action_size=action_size,
        model_dir=model_dir, 
        eval_episode=args.eval_episode,
        eval_render=args.eval_render
    )

    evaluator = Evaluator(config, device)
    best_score = 0
    
    # 评估所有保存的模型
    for f in sorted(os.listdir(model_dir)):
        if f.endswith('.pth'):
            model_path = os.path.join(model_dir, f)
            print(f"Evaluating model: {f}")
            eval_score = evaluator.eval_saved_agent(env, model_path)
            if eval_score > best_score:
                print(f'Best model so far: {f} with score {eval_score}')
                best_score = eval_score

    print('Best mean evaluation score amongst stored models is : ', best_score)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, default="walker", help="DMC domain name")
    parser.add_argument("--task", type=str, default="walk", help="DMC task name")
    parser.add_argument('--eval_episode', type=int, default=10, help='number of episodes to eval')
    parser.add_argument("--action_repeat", type=int, default=1, help="Action repeat")
    parser.add_argument("--eval_render", type=int, default=0, help='to render while evaluation')
    parser.add_argument('--device', default='cuda', help='CUDA or CPU')
    args = parser.parse_args()
    main(args) 