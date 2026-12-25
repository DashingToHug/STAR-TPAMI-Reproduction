import re, py_compile
from pathlib import Path

def patch_torch_load(text):
    out, i, count = [], 0, 0
    needle = "torch.load("
    while True:
        idx = text.find(needle, i)
        if idx == -1:
            out.append(text[i:])
            break
        out.append(text[i:idx + len(needle)])
        pos, depth = idx + len(needle), 1
        while pos < len(text) and depth > 0:
            if text[pos] == '(':
                depth += 1
            elif text[pos] == ')':
                depth -= 1
            pos += 1
        args_str = text[idx + len(needle):pos - 1]
        if "weights_only" in args_str:
            out.append(args_str + ")")
        else:
            sep = "" if args_str.strip() == "" or args_str.rstrip().endswith(",") else ", "
            out.append(args_str + sep + "weights_only=False)")
            count += 1
        i = pos
    return "".join(out), count

modified = []

# 1. NumPy 2.x
p = Path("base/base_dataset.py")
s = p.read_text()
if "np.in1d(" in s:
    p.write_text(s.replace("np.in1d(", "np.isin("))
    modified.append(p)

# 2. Python 3.10+
p = Path("data_loader/custom_transforms.py")
s = p.read_text()
if "collections.Iterable" in s:
    s = s.replace("import collections\n", "import collections\nimport collections.abc\n", 1)
    s = s.replace("collections.Iterable", "collections.abc.Iterable")
    p.write_text(s)
    modified.append(p)

# 3. pandas 2.2.3
p = Path("utils/utils.py")
s = p.read_text()
old_mt = """class MetricTracker:
    def __init__(self, *keys, writer=None, colums=['total', 'counts', 'average']):
        self.writer = writer
        self._data = pd.DataFrame(index=keys, columns=colums)
        self.reset()
        
    def reset(self):
        for col in self._data.columns:
            self._data[col].values[:] = 0

    def update(self, key, value, n=1):
        if self.writer is not None:
            self.writer.add_scalar(key, value)
        self._data.total[key] += value * n
        self._data.counts[key] += n
        self._data.average[key] = self._data.total[key] / self._data.counts[key]

    def avg(self, key):
        return self._data.average[key]
    
    def result(self):
        return dict(self._data.average)"""

new_mt = """class MetricTracker:
    def __init__(self, *keys, writer=None, colums=['total', 'counts', 'average']):
        self.writer = writer
        self._data = pd.DataFrame(0.0, index=keys, columns=colums, dtype=float)
        self.reset()

    def reset(self):
        self._data.loc[:, :] = 0.0

    def update(self, key, value, n=1):
        if self.writer is not None:
            self.writer.add_scalar(key, value)
        self._data.loc[key, 'total'] += float(value) * n
        self._data.loc[key, 'counts'] += n
        self._data.loc[key, 'average'] = self._data.loc[key, 'total'] / self._data.loc[key, 'counts']

    def avg(self, key):
        return self._data.loc[key, 'average']

    def result(self):
        return dict(self._data['average'])"""

if old_mt in s:
    p.write_text(s.replace(old_mt, new_mt, 1))
    modified.append(p)

# 4. parse_config.py
p = Path("utils/parse_config.py")
if p.exists():
    s = p.read_text()
    if "exist_ok=False" in s:
        p.write_text(s.replace("exist_ok=False", "exist_ok=True"))
        modified.append(p)

# 5. base/base_trainer.py
p = Path("base/base_trainer.py")
s = p.read_text()
if "_save_latest_checkpoint" not in s:
    s = "import os\nimport time\nimport shutil\n" + s
    s = s.replace(
        "self.save_prototypes = cfg_trainer['save_prototypes']",
        "self.save_prototypes = cfg_trainer.get('save_prototypes', False)"
    ).replace(
        "self.noise_type = cfg_trainer['noise_type']",
        "self.noise_type = cfg_trainer.get('noise_type', 'dist')"
    ).replace(
        "self.save_norms = cfg_trainer['save_norms']",
        "self.save_norms = cfg_trainer.get('save_norms', False)"
    )

    old_loop = "        for epoch in range(self.start_epoch, self.epochs + 1):\n            result, val_flag = self._train_epoch(epoch)"
    new_loop = (
        "        stop_after = int(os.environ.get('STOP_AFTER_EPOCH', '0'))\n"
        "        for epoch in range(self.start_epoch, self.epochs + 1):\n"
        "            _t0 = time.time()\n"
        "            result, val_flag = self._train_epoch(epoch)\n"
        "            _dt = time.time() - _t0\n"
        "            self.logger.info(f'[计时] Epoch {epoch}/{self.epochs} 耗时: {_dt:.1f} 秒 | 按此估算 {self.epochs} 轮共 {_dt * self.epochs / 60:.1f} 分钟')"
    )
    s = s.replace(old_loop, new_loop, 1)

    old_save = "                if epoch % self.save_period == 0:\n                    self._save_checkpoint(epoch)"
    new_save = (
        "                self._save_latest_checkpoint(epoch)\n"
        "                if epoch % self.save_period == 0:\n"
        "                    self._save_checkpoint(epoch)"
    )
    s = s.replace(old_save, new_save, 1)

    old_end = "        # close TensorboardX"
    new_end = (
        "            if stop_after > 0 and epoch >= stop_after:\n"
        "                self.logger.info(f'[按计划暂停] 已完成并保存 Epoch {epoch}，下次接着跑 Epoch {epoch + 1}！')\n"
        "                break\n\n"
        "        # close TensorboardX"
    )
    s = s.replace(old_end, new_end, 1)

    latest_fn = """
    def _save_latest_checkpoint(self, epoch):
        arch = type(self.model).__name__
        model_obj = self.model.module if isinstance(self.model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else self.model
        state = {
            'arch': arch,
            'epoch': epoch,
            'state_dict': model_obj.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'lr_scheduler': self.lr_scheduler.state_dict(),
            'scaler': self.scaler.state_dict(),
            'monitor_best': self.mnt_best,
        }
        local_tmp = '/content/_ckpt_latest_tmp.pth'
        torch.save(state, local_tmp)
        drive_tmp = str(self.checkpoint_dir / 'checkpoint-latest.pth.tmp')
        drive_final = str(self.checkpoint_dir / 'checkpoint-latest.pth')
        shutil.copyfile(local_tmp, drive_tmp)
        os.replace(drive_tmp, drive_final)
        self.logger.info(f'[断点已保存] {drive_final} (Epoch {epoch})')

"""
    s = s.replace("\ndef label_to_one_hot(", latest_fn + "\ndef label_to_one_hot(", 1)
    p.write_text(s)
    modified.append(p)

# 6. train_voc.py: SKIP_TEST
p = Path("train_voc.py")
s = p.read_text()
if "SKIP_TEST" not in s:
    s = "import os\n" + s
    s = s.replace(
        "    trainer.train()\n    trainer.test()",
        "    trainer.train()\n    if os.environ.get('SKIP_TEST', '0') != '1':\n        trainer.test()",
        1
    )
    p.write_text(s)
    modified.append(p)

# 7. trainer/trainer_voc.py: 增量步骤断网续训保险
p = Path("trainer/trainer_voc.py")
s = p.read_text()
old_inc = "        if epoch == 1:\n            self.pred_numbers = self.compute_pred_number()"
new_inc = "        if not hasattr(self, 'per_iter_prev_number'):\n            self.pred_numbers = self.compute_pred_number()"
if old_inc in s:
    p.write_text(s.replace(old_inc, new_inc, 1))
    modified.append(p)

# 8. 全局 PyTorch 2.6+ 兼容 (含 compute_prototype.py)
for py_file in Path(".").rglob("*.py"):
    if py_file.name == "patch_star.py":
        continue
    t = py_file.read_text(errors="replace")
    orig = t
    t, _ = patch_torch_load(t)
    t = re.sub(r"torch\.cuda\.amp\.autocast\(\)", "torch.amp.autocast('cuda')", t)
    t = t.replace("torch.cuda.amp.autocast(", "torch.amp.autocast('cuda', ")
    t = re.sub(r"torch\.cuda\.amp\.GradScaler\(\)", "torch.amp.GradScaler('cuda')", t)
    t = t.replace("torch.cuda.amp.GradScaler(", "torch.amp.GradScaler('cuda', ")
    if t != orig:
        py_file.write_text(t)
        modified.append(py_file)

# 9. dataset.py LUT 查表加速
p = Path("data_loader/dataset.py")
s = p.read_text()
pattern = re.compile(
    r"([ \t]*)target_transform = tv\.transforms\.Lambda\(\s*\n"
    r"[ \t]*lambda t: t\.apply_\(lambda x: x if x in label_list else self\.masking_value\)\s*\n"
    r"[ \t]*\)\s*\n"
    r"[ \t]*return target_transform\(target\)"
)
def repl(m):
    ind = m.group(1)
    return (
        f"{ind}lut = torch.full((256,), int(self.masking_value), dtype=target.dtype)\n"
        f"{ind}for _v in label_list:\n"
        f"{ind}    if 0 <= int(_v) < 256:\n"
        f"{ind}        lut[int(_v)] = int(_v)\n"
        f"{ind}return lut[target.long()]"
    )
new_s, lut_count = pattern.subn(repl, s)
if lut_count > 0:
    p.write_text(new_s)
    modified.append(p)

for f in sorted(set(modified)):
    py_compile.compile(str(f), doraise=True)
print(f"[ALL PASS] 全部 {len(set(modified))} 个修改文件通过语法检查（含 LUT 加速 {lut_count} 处）！")