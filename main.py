import warnings
warnings.filterwarnings('ignore')
import os
import yaml
import pandas as pd
import sys
from src.models.diagnosis_tasks.diag_workflow import diag_workflow
from src.models.unified_representation.train import train
from src.utils.public_functions import load_samples, hash_init, save_json, save_pkl, load_pkl

dataset = 'RCABENCH'  # "D1" or "D2" or "RCABENCH"
workflow = ['RCL']  # 'AD', 'FT', 'RCL' or any combination of them [list]
# config
config = yaml.load(open(f'config/{dataset}.yaml', 'r'), Loader=yaml.FullLoader)
cases = pd.read_csv(config['path']['case_path'])
# ad_cases_label = load_pkl(config['path']['ad_case_path'])
# node_hash, node_dict, type_hash, type_dict, channel_dict = hash_init(config['path']['hash_dir'])
ad_cases_label,type_hash, type_dict="{}","{}","{}"
node_dict= load_pkl(f"{config['path']['node_dict']}")
print('load config.')
res_dir = f'res/{dataset}'
tmp_dir = f'{res_dir}/tmp'
model_path = f'{res_dir}/model.pkl'
res_path = f'{res_dir}/res.json'
if not os.path.exists(res_dir):
    os.makedirs(res_dir)
# pre-training
train_samples, test_samples = load_samples(config['path']['sample_dir'])
print('load samples.')
input_samples = train_samples if config['train_samples_num'] == 'whole' else train_samples[: config['train_samples_num']]
# if os.path.exists(model_path):
#     model = load_pkl(model_path)
#     print('model loaded.')
# else:
if 2>1:
    model = train(input_samples, config['model_param'])
    save_pkl(model_path, model)
    print('model trained.')

# 反转字典
node_dict = {v: k for k, v in node_dict.items()}  
# diagnosis tasks
tmp_res, eval_res = diag_workflow(config['downstream_param'], model, train_samples, test_samples,
                                cases, ad_cases_label, 
                                node_dict, type_hash, type_dict, channel_dict=None,
                                workflow=workflow)

# save output_results
if not os.path.exists(tmp_dir):
    os.makedirs(tmp_dir)
if 'AD' in tmp_res:
    save_json(f'{tmp_dir}/pre_interval.json', tmp_res['AD']['pre_interval'])
if 'FT' in tmp_res:
    save_json(f'{tmp_dir}/pre_types.json', tmp_res['FT']['pre_types'])
if 'RCL' in tmp_res:
    tmp_res['RCL']['rank_df'].to_csv(f'{tmp_dir}/rank_df.csv', index=False)
# save eval_results
save_json(res_path, eval_res)
