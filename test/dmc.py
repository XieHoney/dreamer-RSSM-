import wandb
import argparse
import os
import torch
import numpy as np
from dreamerv2.utils.dmc_wrapper import DMCWrapper
from dreamerv2.training.config import DMCConfig
from dreamerv2.training.trainer import Trainer
from dreamerv2.training.evaluator import Evaluator

def main(args):
    wandb.login()
    domain_name = args.domain
    task_name = args.task
    exp_id = f"{domain_name}_{task_name}"
    
    # 创建结果目录
    result_dir = os.path.join('results', exp_id)
    model_dir = os.path.join(result_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print('using:', device)
    
    # 创建环境
    env = DMCWrapper(domain_name, task_name, action_repeat=args.action_repeat)
    
    # 获取环境规格
    obs_shape = env.observation_space.shape
    action_size = env.action_space.shape[0]
    
    print(f"Environment: {domain_name}-{task_name}")
    print(f"Observation shape: {obs_shape}")
    print(f"Action size: {action_size}")
    
    # 创建配置
    config = DMCConfig(
        domain_name=domain_name,
        task_name=task_name,
        obs_shape=obs_shape,
        action_size=action_size,
        model_dir=model_dir,
        eval_episode=args.eval_episode,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len
    )
    
    # 创建训练器和评估器
    trainer = Trainer(config, device)
    evaluator = Evaluator(config, device)
    
    # 训练循环
    with wandb.init(project='DreamerV2-DMC', config=config.__dict__):
        print('...training...')
        train_metrics = {}
        trainer.collect_seed_episodes(env)
        obs, _ = env.reset()
        score = 0
        done = False
        prev_rssmstate = trainer.RSSM._init_rssm_state(1)
        prev_action = torch.zeros(1, trainer.action_size).to(trainer.device)
        episode_actor_ent = []
        scores = []
        best_mean_score = 0
        train_episodes = 0
        best_save_path = os.path.join(model_dir, 'models_best.pth')
        
        for iter in range(1, trainer.config.train_steps):  
            if iter % trainer.config.train_every == 0:
                train_metrics = trainer.train_batch(train_metrics)
            if iter % trainer.config.slow_target_update == 0:
                trainer.update_target()                
            if iter % trainer.config.save_every == 0:
                trainer.save_model(iter)
                
            with torch.no_grad():
                embed = trainer.ObsEncoder(torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(trainer.device))  
                _, posterior_rssm_state = trainer.RSSM.rssm_observe(embed, prev_action, not done, prev_rssmstate)
                model_state = trainer.RSSM.get_model_state(posterior_rssm_state)
                action, action_dist = trainer.ActionModel(model_state)
                action = trainer.ActionModel.add_exploration(action, iter).detach()
                action_ent = torch.mean(action_dist.entropy()).item()
                episode_actor_ent.append(action_ent)

            next_obs, rew, terminated, truncated, info = env.step(action.squeeze(0).cpu().numpy())
            done = terminated or truncated
            obs_to_store = obs
            if isinstance(obs, tuple):
                obs_to_store = obs[0]
            next_obs_to_store = next_obs
            if isinstance(next_obs, tuple):
                next_obs_to_store = next_obs[0]
            score += rew

            if done:
                train_episodes += 1
                trainer.buffer.add(obs_to_store, action.squeeze(0).cpu().numpy(), rew, done)
                train_metrics['train_rewards'] = score
                train_metrics['action_ent'] = np.mean(episode_actor_ent)
                train_metrics['train_steps'] = iter
                wandb.log(train_metrics, step=train_episodes)
                scores.append(score)
                if len(scores) > 100:
                    scores.pop(0)
                    current_average = np.mean(scores)
                    if current_average > best_mean_score:
                        best_mean_score = current_average 
                        print('saving best model with mean score : ', best_mean_score)
                        save_dict = trainer.get_save_dict()
                        torch.save(save_dict, best_save_path)
                
                obs, _ = env.reset()
                score = 0
                done = False
                prev_rssmstate = trainer.RSSM._init_rssm_state(1)
                prev_action = torch.zeros(1, trainer.action_size).to(trainer.device)
                episode_actor_ent = []
            else:
                trainer.buffer.add(obs_to_store, action.squeeze(0).detach().cpu().numpy(), rew, done)
                obs = next_obs_to_store
                prev_rssmstate = posterior_rssm_state
                prev_action = action

        # 评估最佳模型
        print('Evaluating best model...')
        evaluator.eval_saved_agent(env, best_save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, default="walker", help="DMC domain name")
    parser.add_argument("--task", type=str, default="walk", help="DMC task name")
    parser.add_argument("--action_repeat", type=int, default=1, help="Action repeat")
    parser.add_argument("--eval_episode", type=int, default=10, help="Evaluation episodes")
    parser.add_argument("--train_steps", type=int, default=int(1e6), help="Training steps")
    parser.add_argument("--batch_size", type=int, default=50, help="Batch size")
    parser.add_argument("--seq_len", type=int, default=50, help="Sequence length")
    parser.add_argument("--device", default="cuda", help="Device to use")
    args = parser.parse_args()
    main(args) 