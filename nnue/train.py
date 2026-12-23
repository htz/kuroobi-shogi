# NNUE training (requires a GPU: PyTorch MPS)
# Usage: python3 train.py --data '<training-data>.rec' --epochs 30 --out net.bin
# Input: 101-byte records written by psvconv (board 81, pieces in hand 14, side to move 1, score i16, ply u16, result i8)
# Architecture: features (absolute piece squares 2*14*81 + pieces in hand 2*38 + king zone) -> hidden (own and opponent perspective) -> SCReLU -> output (8 buckets)
# hidden and --kz must match H and KZ in the engine's nnue.rs
import argparse, glob, math, struct, time
import torch
import torch.nn as nn

REC = 101
NB = 2 * 14 * 81          # board features
HAND_MAX = [18, 4, 4, 4, 4, 2, 2]   # pawn lance knight silver gold bishop rook
HAND_OFF = [0, 18, 22, 26, 30, 34, 36]
NH = 38                   # hand features per side
NF = NB + 2 * NH          # 2344
BUCKETS = 8
SCALE = 600                        # scale for converting score to win rate
# KNQ2 scales: input layer x QA, SCReLU value a = clamp(x, 0, 1)^2 x AS, output layer weights x QB
QA, AS, QB = 1024, 8192, 512

def build_hand_table():
    # 14 hand counts (black 7 + white 7) -> 76 "holds at least k+1 of this piece" features
    src, kth, feat = [], [], []
    for c in range(2):
        for t in range(7):
            for k in range(HAND_MAX[t]):
                src.append(c * 7 + t); kth.append(k); feat.append(c * NH + HAND_OFF[t] + k)
    return torch.tensor(src), torch.tensor(kth), torch.tensor(feat)

# King-zone features (KZ): for each perspective, pieces within the (2*KZ+1)^2 squares around the own king and the enemy king, encoded by position relative to that king
KZ = 3
def nz():
    return 0 if KZ == 0 else 2 * 28 * (2 * KZ + 1) ** 2

class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.ft = nn.Linear(NF + nz(), hidden)
        self.out = nn.Linear(2 * hidden, BUCKETS)
        nn.init.uniform_(self.ft.weight, -0.05, 0.05)
        nn.init.zeros_(self.ft.bias)
    def forward(self, x_us, x_them, bucket):
        a = torch.cat([self.ft(x_us), self.ft(x_them)], dim=1).clamp(0, 1)
        o = self.out(a * a)
        return o.gather(1, bucket[:, None]).squeeze(1)

def features(rec, dev, hand_tab, mirror):
    """Records (B,101) uint8 -> multi-hot for own and opponent perspective, bucket, targets"""
    B = rec.shape[0]
    board = rec[:, :81].long()
    if mirror:
        board = board.view(B, 9, 9).flip(2).reshape(B, 81)   # mirror left-right (file = square % 9)
    hand = rec[:, 81:95].long()
    stm = rec[:, 95].long()
    typ = board & 15
    col = board >> 4
    sq = torch.arange(81, device=dev)[None, :].expand(B, 81)
    src, kth, feat = hand_tab
    has = hand[:, src] > kth[None, :]                        # (B,76)
    xs = []
    for p in range(2):                                        # p = perspective color
        psq = sq if p == 0 else 80 - sq
        idx = ((col ^ p) * 14 + (typ - 1)) * 81 + psq
        idx = torch.where(typ > 0, idx, torch.full_like(idx, NF + nz()))   # empty squares go to the dump column (last)
        hf = NB + (feat if p == 0 else (feat + NH) % (2 * NH))
        hidx = torch.where(has, hf[None, :].expand(B, -1), torch.full((B, hf.shape[0]), NF + nz(), device=dev))
        parts = [idx, hidx]
        if KZ > 0:
            W = 2 * KZ + 1
            pf, pr = psq % 9, psq // 9                                 # file and rank of the square from perspective p
            for zk, kc in enumerate((p, 1 - p)):                       # 0: around own king, 1: around enemy king
                ksq = ((typ == 8) & (col == kc)).float().argmax(1)     # board square (before perspective transform)
                kp = ksq if p == 0 else 80 - ksq
                df = pf - (kp % 9)[:, None]
                dr = pr - (kp // 9)[:, None]
                inz = (typ > 0) & (df.abs() <= KZ) & (dr.abs() <= KZ)
                zi = NF + zk * 28 * W * W + ((col ^ p) * 14 + (typ - 1)) * W * W + (dr + KZ) * W + (df + KZ)
                parts.append(torch.where(inz, zi, torch.full_like(zi, NF + nz())))
        x = torch.zeros(B, NF + nz() + 1, device=dev)
        x.scatter_(1, torch.cat(parts, dim=1), 1.0)
        xs.append(x[:, :NF + nz()])
    us = torch.where(stm[:, None] == 0, xs[0], xs[1])
    them = torch.where(stm[:, None] == 0, xs[1], xs[0])
    bucket = (hand.sum(1) // 2).clamp(max=BUCKETS - 1)
    score = (rec[:, 96].to(torch.int32) | (rec[:, 97].to(torch.int32) << 8))
    score = torch.where(score >= 32768, score - 65536, score).float()
    result = rec[:, 100].to(torch.int8).float()              # 1 / 0 / -1
    return us, them, bucket, score, result

def load_data(pattern):
    """Concatenate the training data into one file (created if missing) and read it via mmap.
    No copy is made, so concurrent training runs share the OS page cache"""
    import hashlib, mmap, os, warnings
    files = sorted(glob.glob(pattern))
    tag = hashlib.md5('\n'.join(f'{os.path.abspath(f)}:{os.path.getsize(f)}' for f in files).encode()).hexdigest()[:8]
    path = os.path.join(os.path.dirname(os.path.abspath(files[0])), f'all_{tag}.rec')
    if not os.path.exists(path):
        with open(path + '.tmp', 'wb') as out:
            for f in files:
                with open(f, 'rb') as src:
                    while chunk := src.read(1 << 26):
                        out.write(chunk)
        os.replace(path + '.tmp', path)
    f = open(path, 'rb')
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # warning about a read-only buffer (harmless, nothing is written)
        return torch.frombuffer(mm, dtype=torch.uint8).view(-1, REC)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=16384)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lam', type=float, default=0.7, help='weight of the search score (the rest is the game result)')
    ap.add_argument('--out', default='net.bin')
    ap.add_argument('--init', help='weights to resume from (the .pt saved alongside the export, or KNQ2)')
    ap.add_argument('--gap', type=int, help='exclude from training positions in check and positions whose quiescence-vs-static-eval gap (.gap) exceeds this (validation unchanged)')
    ap.add_argument('--warmup', type=float, default=0.05, help='fraction of steps for learning-rate warmup')
    ap.add_argument('--kz', type=int, default=3, help='radius of king-zone features (3 means 7x7)')
    ap.add_argument('--chunk', type=int, help='do not concatenate the data; each epoch, shuffle file order and load this many files at a time into memory, shuffled (for data that does not fit in memory)')
    ap.add_argument('--val-file', help='validation file for --chunk (not used for training; first 200,000 positions)')
    args = ap.parse_args()
    global KZ
    KZ = args.kz
    assert torch.backends.mps.is_available(), 'GPU (MPS) not available'
    dev = torch.device('mps')
    if args.chunk:
        import os
        files = [f for f in sorted(glob.glob(args.data)) if os.path.abspath(f) != os.path.abspath(args.val_file)]
        sizes = [os.path.getsize(f) // REC for f in files]
        with open(args.val_file, 'rb') as f:
            vb = bytearray(f.read(200_000 * REC))
        data = torch.frombuffer(vb, dtype=torch.uint8).view(-1, REC)
        n_val = data.shape[0]
        val_idx = torch.arange(n_val)
        train_idx = range(sum(sizes))   # only the count is used
        n = sum(sizes) + n_val
        print(f'reading {len(files)} files, {args.chunk} at a time', flush=True)
    else:
        data = load_data(args.data)
        n = data.shape[0]
    if not args.chunk:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
        n_val = max(1, min(n // 50, 200_000))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
    if args.gap is not None:
        gb = bytearray()
        for f in sorted(glob.glob(args.data)):
            gb += open(f[:-4] + '.gap', 'rb').read()
        gap = torch.frombuffer(gb, dtype=torch.int16)
        assert gap.shape[0] == n, '.gap count does not match records'
        before = len(train_idx)
        train_idx = train_idx[gap[train_idx].int() <= args.gap]
        print(f'filtered to gap <= {args.gap}: train {before:,} -> {len(train_idx):,}', flush=True)
    print(f'positions {n:,} (train {len(train_idx):,} / val {n_val:,})  hidden {args.hidden}', flush=True)
    hand_tab = tuple(t.to(dev) for t in build_hand_table())
    net = Net(args.hidden)
    if args.init:
        load(net, args.init, args.hidden)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps = args.epochs * math.ceil(len(train_idx) / args.batch)
    if args.chunk:
        steps += args.epochs * math.ceil(len(files) / args.chunk)   # extra partial batch per file group
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=args.warmup)

    def loss_of(rec, mirror):
        us, them, bucket, score, result = features(rec.to(dev), dev, hand_tab, mirror)
        target = args.lam * torch.sigmoid(score / SCALE) + (1 - args.lam) * (result + 1) / 2
        pred = torch.sigmoid(net(us, them, bucket))
        return ((pred - target) ** 2).mean()

    def val_loss():
        net.eval()
        with torch.no_grad():
            return sum(loss_of(data[val_idx[i:i + 65536]], False).item() * len(val_idx[i:i + 65536]) for i in range(0, n_val, 65536)) / n_val

    if args.init:
        print(f'val of loaded weights {val_loss():.6f}', flush=True)
    def batches():
        if not args.chunk:
            order = train_idx[torch.randperm(len(train_idx))]
            for i in range(0, len(order), args.batch):
                yield data[order[i:i + args.batch]]
            return
        fo = torch.randperm(len(files)).tolist()
        for g in range(0, len(fo), args.chunk):
            buf = bytearray()
            for k in fo[g:g + args.chunk]:
                with open(files[k], 'rb') as f:
                    buf += f.read(sizes[k] * REC)
            part = torch.frombuffer(buf, dtype=torch.uint8).view(-1, REC)
            order = torch.randperm(part.shape[0])
            for i in range(0, len(order), args.batch):
                yield part[order[i:i + args.batch]]
            del part, buf

    for ep in range(args.epochs):
        t0 = time.time()
        net.train()
        tot, cnt = 0.0, 0
        for rec in batches():
            loss = loss_of(rec, mirror=bool(torch.rand(1) < 0.5))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                # keep within the exported output-weight range (+-1014 = 1.98 * QB)
                net.out.weight.clamp_(-1.98, 1.98)
            tot += loss.item() * len(rec); cnt += len(rec)
        vl = val_loss()
        print(f'epoch {ep + 1}/{args.epochs}  train {tot / cnt:.6f}  val {vl:.6f}  {time.time() - t0:.0f} s', flush=True)
        export(net, args.out, args.hidden)

def export(net, path, hidden):
    """Quantize and export (format KNQ2): header (magic, hidden, NF, BUCKETS) / input weights i16 [NF][hidden] (x QA)
    / biases i16 [hidden] / output weights i16 [BUCKETS][2*hidden] (x QB) / output biases i32 [BUCKETS] (x AS * QB).
    Float weights are also saved to path + '.pt' (resume training from there)"""
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, path + '.pt')
    w = (net.ft.weight.detach().cpu().t() * QA).round().clamp(-32767, 32767).to(torch.int16)     # [NF][hidden]
    b = (net.ft.bias.detach().cpu() * QA).round().clamp(-32767, 32767).to(torch.int16)
    ow = (net.out.weight.detach().cpu() * QB).round().clamp(-1014, 1014).to(torch.int16)       # [BUCKETS][2*hidden]
    ob = (net.out.bias.detach().cpu() * AS * QB).round().to(torch.int32)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIIIIII4x', b'KNQ2', hidden, NF + nz(), BUCKETS, 1, 2, KZ))
        for t in (w, b, ow, ob):
            f.write(struct.pack('<%d%s' % (t.numel(), 'h' if t.dtype == torch.int16 else 'i'), *t.reshape(-1).tolist()))

def load(net, path, hidden):
    """Load weights: .pt as floats, KNQ2 dequantized"""
    if path.endswith('.pt'):
        net.load_state_dict(torch.load(path, map_location='cpu'))
        return
    raw = open(path, 'rb').read()
    magic, h, nf, nb, kb, wb, kz = struct.unpack_from('<4sIIIIII', raw)
    assert magic == b'KNQ2' and h == hidden and nf == NF + nz() and nb == BUCKETS and kb == 1 and wb == 2 and kz == KZ, 'weight shape mismatch'
    o = 32
    def take(code, n):
        nonlocal o
        a = struct.unpack_from('<%d%s' % (n, code), raw, o); o += struct.calcsize('<%d%s' % (n, code))
        return torch.tensor(a, dtype=torch.float32)
    w = take('h', (NF + nz()) * hidden).view(NF + nz(), hidden)
    b = take('h', hidden)
    ow = take('h', BUCKETS * 2 * hidden).view(BUCKETS, 2 * hidden)
    ob = take('i', BUCKETS)
    assert o == len(raw)
    with torch.no_grad():
        net.ft.weight.copy_(w.t() / QA)
        net.ft.bias.copy_(b / QA)
        net.out.weight.copy_(ow / QB)
        net.out.bias.copy_(ob / (AS * QB))

if __name__ == '__main__':
    main()
