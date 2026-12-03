import os
import time
import torch
import torch.nn as nn
from torchmetrics import MeanMetric
from model import TMSANet
from utils import (
    set_seed, load_train_data, load_val_data,
    calc_loss,calc_acc, warmup_scheduler
)
from config import Config as cfg
from evaluate import evaluate
def train_step(inputs, tar_box, tar_cate, transformer, optimizer, train_loss, loss_object1, loss_object2, a, b):
    tar_inp = tar_box
    cls_real = tar_cate
    box_real = tar_box
    optimizer.zero_grad()
    cls, box, _ = transformer(inputs=inputs,
                           targets=tar_inp,
                           training=True)
    loss1, loss2 = calc_loss(cls_real, box_real, cls, box, cls_loss_fn=loss_object1, reg_loss_fn=loss_object2)
    total_loss = a * loss1 + b * loss2
    total_loss.backward()
    optimizer.step()
    train_loss.update(total_loss.item())


def main():
    set_seed(42)

    train_paths = {
        'signal': '/home/sp604clx/clx/data_5/train/signal_50400.mat',
        'det': '/home/sp604clx/clx/data_5/train/label_box_50400.mat',
        'cate': '/home/sp604clx/clx/data_5/train/label_cate_50400.mat'
    }
    val_paths = {
        'signal':'/home/sp604clx/clx/data_5/val/signal_16800.mat',
        'det':'/home/sp604clx/clx/data_5/val/label_box_16800.mat',
        'cate':'/home/sp604clx/clx/data_5/val/label_cate_16800.mat'
    }

    train_loader, inp_vocab_size, vocab_size, num_class = load_train_data(
        train_paths['signal'], train_paths['det'], train_paths['cate']    )
    
    val_loader, val_det_labels, val_cate_labels = load_val_data(
        val_paths['signal'], val_paths['det'], val_paths['cate']    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    max_len_en = train_loader.dataset.tensors[0].shape[1]
    max_len = train_loader.dataset.tensors[1].shape[1]
    n_patch = int((1000 - cfg.p_size) / (cfg.p_size - cfg.overlap) + 1)
    total_steps = cfg.EPOCHS * len(train_loader)

    model = TMSANet(
        cfg.n_layers, cfg.model_dim, cfg.dff,
        num_class, max_len_en, max_len,
        cfg.p_size, cfg.overlap, n_patch,
        cfg.batch_size, cfg.drop_rate
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=cfg.learning_rate, 
        betas=(0.9, 0.98), 
        eps=1e-9
    )
    scheduler = warmup_scheduler(optimizer, cfg.warm_steps, total_steps)

    cls_loss_fn = nn.CrossEntropyLoss()
    reg_loss_fn = nn.MSELoss()
    train_loss = MeanMetric().to(device)

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    best_acc = 0

    ckpt_path = os.path.join(cfg.ckpt_dir, 'latest.pth')
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        print("Loaded latest checkpoint")

    for epoch in range(cfg.EPOCHS):
        start = time.time()
        train_loss.reset()
        model.train()
        
        for batch, (x, det_true, cate_true) in enumerate(train_loader):
            x = x.to(device)
            det_true = det_true.to(device)
            cate_true = cate_true.to(device)
            a=cfg.a
            b=cfg.b
            train_step(x, det_true, cate_true, model, optimizer, train_loss, cls_loss_fn, reg_loss_fn,a,b)
            scheduler.step()
        
        model.eval()
        with torch.no_grad():
            det_pred, cate_pred, pd, pfa, _ = evaluate(
                val_loader, vocab_size, max_len, model, device
            )
            acc = calc_acc(torch.tensor(cate_pred), val_cate_labels)

        print(f'Epoch {epoch + 1}, Validation Accuracy: {acc:.4f}, PD: {pd:.4f},PFA:{pfa:.4f}')
        print(f"Epoch {epoch + 1} training time: {time.time() - start:.2f} seconds")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                'model': model.state_dict(), 
                'optimizer': optimizer.state_dict()
            }, os.path.join(cfg.ckpt_dir, 'best.pth'))
            print(f'Epoch {epoch + 1}, saved best model.')
        torch.save({
            'model': model.state_dict(), 
            'optimizer': optimizer.state_dict()
        }, ckpt_path)


if __name__ == '__main__':
    main()