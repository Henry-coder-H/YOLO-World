#!/usr/bin/env python3
"""
绘制多个训练日志的损失曲线
"""
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 训练日志目录
log_dirs = [
    '/data_center/data2/backup/huangsiyu/YOLO-World/work_dirs/yolo_world_v2_x_vlpan_bn_2e-4_80e_8gpus_mask-refine_finetune_coco/20251118_160055',
    '/data_center/data2/backup/huangsiyu/YOLO-World/work_dirs/yolo_world_v2_x_vlpan_bn_2e-4_80e_8gpus_mask-refine_finetune_coco/20251116_215723',
    '/data_center/data2/backup/huangsiyu/YOLO-World/work_dirs/yolo_world_v2_x_vlpan_bn_2e-4_80e_8gpus_mask-refine_finetune_coco/20251117_173536',
    '/data_center/data2/backup/huangsiyu/YOLO-World/work_dirs/yolo_world_v2_x_vlpan_bn_2e-4_80e_8gpus_mask-refine_finetune_coco/20251117_173622',
]

# 实验名称（从目录名提取）
experiment_names = [
    '20251118_160055',
    '20251116_215723',
    '20251117_173536',
    '20251117_173622',
]

def load_scalars_json(json_path):
    """加载scalars.json文件"""
    data = {
        'iter': [],
        'epoch': [],
        'loss': [],
        'loss_cls': [],
        'loss_bbox': [],
        'loss_dfl': [],
        'lr': [],
    }
    
    if not os.path.exists(json_path):
        print(f"Warning: {json_path} not found")
        return data
    
    with open(json_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                data['iter'].append(record.get('iter', record.get('step', 0)))
                data['epoch'].append(record.get('epoch', 0))
                data['loss'].append(record.get('loss', 0))
                data['loss_cls'].append(record.get('loss_cls', 0))
                data['loss_bbox'].append(record.get('loss_bbox', 0))
                data['loss_dfl'].append(record.get('loss_dfl', 0))
                lr = record.get('lr', record.get('base_lr', 0))
                if isinstance(lr, (int, float)) and not np.isinf(lr):
                    data['lr'].append(lr)
                else:
                    data['lr'].append(0)
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line in {json_path}: {e}")
                continue
    
    return data

def merge_training_logs(all_data):
    """合并多个训练日志为一条连续的曲线"""
    # 将所有数据点收集到一个列表中
    all_records = []
    for data in all_data:
        for i in range(len(data['iter'])):
            all_records.append({
                'iter': data['iter'][i],
                'epoch': data['epoch'][i],
                'loss': data['loss'][i],
                'loss_cls': data['loss_cls'][i],
                'loss_bbox': data['loss_bbox'][i],
                'loss_dfl': data['loss_dfl'][i],
                'lr': data['lr'][i] if i < len(data['lr']) else 0
            })
    
    # 按iter排序
    all_records.sort(key=lambda x: x['iter'])
    
    # 合并为单个数据字典
    merged_data = {
        'iter': [r['iter'] for r in all_records],
        'epoch': [r['epoch'] for r in all_records],
        'loss': [r['loss'] for r in all_records],
        'loss_cls': [r['loss_cls'] for r in all_records],
        'loss_bbox': [r['loss_bbox'] for r in all_records],
        'loss_dfl': [r['loss_dfl'] for r in all_records],
        'lr': [r['lr'] for r in all_records]
    }
    
    return merged_data

def plot_loss_curves(all_data, experiment_names, output_dir='.', merge_logs=True):
    """绘制损失曲线"""
    # 如果merge_logs为True，合并所有日志为一条曲线
    if merge_logs and len(all_data) > 1:
        print("Merging training logs into a single continuous curve...")
        merged_data = merge_training_logs(all_data)
        plot_data = [merged_data]
        plot_names = ['Merged Training']
    else:
        plot_data = all_data
        plot_names = experiment_names
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Training Loss Curves', fontsize=16, fontweight='bold')
    
    # 颜色列表
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    # 1. 总损失 (Total Loss)
    ax1 = axes[0, 0]
    for i, (name, data) in enumerate(zip(plot_names, plot_data)):
        if len(data['iter']) > 0:
            ax1.plot(data['iter'], data['loss'], label=name, color=colors[i % len(colors)], 
                    linewidth=1.5, alpha=0.8)
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Total Loss', fontsize=12)
    ax1.set_title('Total Loss vs Iteration', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. 分类损失 (Classification Loss)
    ax2 = axes[0, 1]
    for i, (name, data) in enumerate(zip(plot_names, plot_data)):
        if len(data['iter']) > 0:
            ax2.plot(data['iter'], data['loss_cls'], label=name, color=colors[i % len(colors)], 
                    linewidth=1.5, alpha=0.8)
    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Classification Loss', fontsize=12)
    ax2.set_title('Classification Loss vs Iteration', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. 边界框损失 (BBox Loss)
    ax3 = axes[1, 0]
    for i, (name, data) in enumerate(zip(plot_names, plot_data)):
        if len(data['iter']) > 0:
            ax3.plot(data['iter'], data['loss_bbox'], label=name, color=colors[i % len(colors)], 
                    linewidth=1.5, alpha=0.8)
    ax3.set_xlabel('Iteration', fontsize=12)
    ax3.set_ylabel('BBox Loss', fontsize=12)
    ax3.set_title('BBox Loss vs Iteration', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 4. DFL损失 (Distribution Focal Loss)
    ax4 = axes[1, 1]
    for i, (name, data) in enumerate(zip(plot_names, plot_data)):
        if len(data['iter']) > 0:
            ax4.plot(data['iter'], data['loss_dfl'], label=name, color=colors[i % len(colors)], 
                    linewidth=1.5, alpha=0.8)
    ax4.set_xlabel('Iteration', fontsize=12)
    ax4.set_ylabel('DFL Loss', fontsize=12)
    ax4.set_title('DFL Loss vs Iteration', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    output_path = os.path.join(output_dir, 'training_losses_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {output_path}")
    
    # 也保存一个按epoch的版本
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
    fig2.suptitle('Training Loss Curves (by Epoch)', fontsize=16, fontweight='bold')
    
    # 按epoch聚合数据（取每个epoch的平均值）
    for i, (name, data) in enumerate(zip(plot_names, plot_data)):
        if len(data['epoch']) == 0:
            continue
        
        # 按epoch分组
        epoch_data = {}
        for epoch, loss, loss_cls, loss_bbox, loss_dfl in zip(
            data['epoch'], data['loss'], data['loss_cls'], 
            data['loss_bbox'], data['loss_dfl']
        ):
            if epoch not in epoch_data:
                epoch_data[epoch] = {'loss': [], 'loss_cls': [], 'loss_bbox': [], 'loss_dfl': []}
            epoch_data[epoch]['loss'].append(loss)
            epoch_data[epoch]['loss_cls'].append(loss_cls)
            epoch_data[epoch]['loss_bbox'].append(loss_bbox)
            epoch_data[epoch]['loss_dfl'].append(loss_dfl)
        
        # 计算每个epoch的平均值
        epochs = sorted(epoch_data.keys())
        avg_loss = [np.mean(epoch_data[e]['loss']) for e in epochs]
        avg_loss_cls = [np.mean(epoch_data[e]['loss_cls']) for e in epochs]
        avg_loss_bbox = [np.mean(epoch_data[e]['loss_bbox']) for e in epochs]
        avg_loss_dfl = [np.mean(epoch_data[e]['loss_dfl']) for e in epochs]
        
        axes2[0, 0].plot(epochs, avg_loss, label=name, color=colors[i % len(colors)], 
                        linewidth=2, marker='o', markersize=3, alpha=0.8)
        axes2[0, 1].plot(epochs, avg_loss_cls, label=name, color=colors[i % len(colors)], 
                        linewidth=2, marker='o', markersize=3, alpha=0.8)
        axes2[1, 0].plot(epochs, avg_loss_bbox, label=name, color=colors[i % len(colors)], 
                        linewidth=2, marker='o', markersize=3, alpha=0.8)
        axes2[1, 1].plot(epochs, avg_loss_dfl, label=name, color=colors[i % len(colors)], 
                        linewidth=2, marker='o', markersize=3, alpha=0.8)
    
    axes2[0, 0].set_xlabel('Epoch', fontsize=12)
    axes2[0, 0].set_ylabel('Total Loss', fontsize=12)
    axes2[0, 0].set_title('Total Loss vs Epoch', fontsize=13, fontweight='bold')
    axes2[0, 0].legend(fontsize=10)
    axes2[0, 0].grid(True, alpha=0.3)
    
    axes2[0, 1].set_xlabel('Epoch', fontsize=12)
    axes2[0, 1].set_ylabel('Classification Loss', fontsize=12)
    axes2[0, 1].set_title('Classification Loss vs Epoch', fontsize=13, fontweight='bold')
    axes2[0, 1].legend(fontsize=10)
    axes2[0, 1].grid(True, alpha=0.3)
    
    axes2[1, 0].set_xlabel('Epoch', fontsize=12)
    axes2[1, 0].set_ylabel('BBox Loss', fontsize=12)
    axes2[1, 0].set_title('BBox Loss vs Epoch', fontsize=13, fontweight='bold')
    axes2[1, 0].legend(fontsize=10)
    axes2[1, 0].grid(True, alpha=0.3)
    
    axes2[1, 1].set_xlabel('Epoch', fontsize=12)
    axes2[1, 1].set_ylabel('DFL Loss', fontsize=12)
    axes2[1, 1].set_title('DFL Loss vs Epoch', fontsize=13, fontweight='bold')
    axes2[1, 1].legend(fontsize=10)
    axes2[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path2 = os.path.join(output_dir, 'training_losses_by_epoch.png')
    plt.savefig(output_path2, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {output_path2}")
    
    plt.close('all')

def main():
    """主函数"""
    print("Loading training logs...")
    
    all_data = []
    valid_names = []
    for log_dir, name in zip(log_dirs, experiment_names):
        scalars_path = os.path.join(log_dir, 'vis_data', 'scalars.json')
        print(f"Loading: {scalars_path}")
        if not os.path.exists(scalars_path):
            print(f"  Warning: {scalars_path} not found, skipping...")
            continue
        data = load_scalars_json(scalars_path)
        if len(data['iter']) > 0:
            all_data.append(data)
            valid_names.append(name)
            print(f"  Loaded {len(data['iter'])} records")
        else:
            print(f"  Warning: No data found in {scalars_path}, skipping...")
    
    if len(all_data) == 0:
        print("Error: No valid training logs found!")
        return
    
    print(f"\nSuccessfully loaded {len(all_data)} training logs")
    print("\nPlotting loss curves (merging into single curve)...")
    output_dir = '/data_center/data2/backup/huangsiyu/YOLO-World/work_dirs/yolo_world_v2_x_vlpan_bn_2e-4_80e_8gpus_mask-refine_finetune_coco'
    plot_loss_curves(all_data, valid_names, output_dir, merge_logs=True)
    
    print("\nDone!")

if __name__ == '__main__':
    main()

