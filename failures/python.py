import random, time, torch, torch.nn as nn, torch.nn.functional as F

for i in range(10, 0, -1):
    print(f"T-{i}")
    time.sleep(1)
print("LIFTOFF\033[2J")

P, W, H = 23, 60, 18
x = torch.cartesian_prod(torch.arange(P), torch.arange(P))
y = x.sum(1) % P
model = nn.Sequential(nn.Embedding(P, 32), nn.Flatten(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, P))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
g = [[" "] * W for _ in range(H)]

def fall():
    for r in range(H-2, -1, -1):
        for c in range(W):
            if g[r][c] == ".":
                for n in (c, *random.sample((c-1, c+1), 2)):
                    if 0 <= n < W and g[r+1][n] == " ":
                        g[r][c], g[r+1][n] = " ", "."
                        break

for step in range(W * 10):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    if g[0][step // 10] == " " and step % 10 < loss.item() * 4:
        g[0][step // 10] = "."
    fall()
    print("\033[H" + "\n".join("".join(r) for r in g))
    print(f"step {step:3d} | loss {loss.item():.4f}")
    time.sleep(0.02)

for _ in range(H):
    fall()
    print("\033[H" + "\n".join("".join(r) for r in g))
    time.sleep(0.05)
