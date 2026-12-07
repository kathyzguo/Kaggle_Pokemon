import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Pokemon battle-advantage model (greyscale 32x32 pairs -> score in [0, 10]).

Structure:
  img (1x32x32) --[shared WideResNet encoder]--> z (256)
  z --[classifier]--> identity logits (1025) --softmax--> p
  p @ IdentityEmbedding (1025 x 64) --> e          (soft identity lookup)
  [z, e] --[fusion MLP]--> h (128)
  h --> strength s (scalar), matchup vector u (32)
  logit = (s_a - s_b) + u_a^T W u_b,  W = M - M^T  (skew-symmetric)
  score = 10 * sigmoid(logit)   -> guarantees score(A,B) = 10 - score(B,A)
"""

NUM_POKEMON = 1025

# ---------------------------------------------------------------- encoder
class WideBasic(nn.Module):
    def __init__(self, c_in, c_out, stride, dropout=0.3):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Conv2d(c_in, c_out, 1, stride, bias=False)
            if stride != 1 or c_in != c_out else nn.Identity()
        )

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(self.drop(F.relu(self.bn2(out))))
        return out + self.shortcut(x)


class Encoder(nn.Module):
    """WideResNet-28-4 style, 1 input channel, 32x32 -> embed_dim."""
    def __init__(self, depth=28, widen=4, embed_dim=256):
        super().__init__()
        n = (depth - 4) // 6
        widths = [16, 16 * widen, 32 * widen, 64 * widen]
        self.stem = nn.Conv2d(1, widths[0], 3, 1, 1, bias=False)  # greyscale input
        layers, c = [], widths[0]
        for i, stride in enumerate([1, 2, 2]):                     # 32 -> 16 -> 8
            for j in range(n):
                layers.append(WideBasic(c, widths[i + 1], stride if j == 0 else 1))
                c = widths[i + 1]
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(c)
        self.proj = nn.Linear(c, embed_dim)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.adaptive_avg_pool2d(F.relu(self.bn(x)), 1).flatten(1)
        return self.proj(x)


# ---------------------------------------------------------------- full model
class MatchupModel(nn.Module):
    def __init__(self, embed_dim=256, id_dim=64, hidden=128, matchup_dim=32,
                 matchup_term=True, detach_p=False):
        super().__init__()
        self.matchup_term = matchup_term  # False -> strength-only (Elo-style) baseline
        self.detach_p = detach_p          # True -> score loss can't reshape the classifier
        self.encoder = Encoder(embed_dim=embed_dim)
        self.classifier = nn.Linear(embed_dim, NUM_POKEMON)
        self.id_embedding = nn.Parameter(torch.randn(NUM_POKEMON, id_dim) * 0.02)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + id_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.strength = nn.Linear(hidden, 1)
        self.matchup = nn.Linear(hidden, matchup_dim)
        self.M = nn.Parameter(torch.randn(matchup_dim, matchup_dim) * 0.01)

    def represent(self, img):
        z = self.encoder(img)
        id_logits = self.classifier(z)
        p = id_logits.float().softmax(-1)
        if self.detach_p:
            p = p.detach()
        e = p @ self.id_embedding                # soft identity embedding
        h = self.fusion(torch.cat([z, e], -1))
        return h, id_logits

    def forward(self, img_a, img_b):
        h_a, id_a = self.represent(img_a)
        h_b, id_b = self.represent(img_b)
        W = self.M - self.M.T                     # skew-symmetric
        u_a, u_b = self.matchup(h_a), self.matchup(h_b)
        strength = self.strength(h_a) - self.strength(h_b)
        if self.matchup_term:
            inter = ((u_a @ W) * u_b).sum(-1, keepdim=True)
        else:
            inter = torch.zeros_like(strength)
        logit = (strength + inter).squeeze(-1)
        return logit, id_a, id_b                  # score = 10 * sigmoid(logit)

    @torch.no_grad()
    def predict_score(self, img_a, img_b):
        return 10 * torch.sigmoid(self(img_a, img_b)[0])


# ---------------------------------------------------------------- loss
def matchup_loss(model, img_a, img_b, score, label_a, label_b,
                 lam=1.0, pseudo_threshold=0.97, use_pseudo=False, temperature=1.0):
    """
    score: (B,) in [0, 10]
    label_a / label_b: (B,) identity in [0, 1024], or -1 when unlabeled (the 30%)

    One forward pass only: the head is exactly antisymmetric, so the (B, A) ordering
    gives logit_ba = -logit_ab and an identical loss. Swapping adds nothing.
    temperature: fitted on validation; only used to calibrate pseudo-label confidence.
    """
    target = (score / 10.0).float()
    logit, id_a, id_b = model(img_a, img_b)
    loss_score = F.binary_cross_entropy_with_logits(logit.float(), target)

    logits = torch.cat([id_a, id_b]).float()
    labels = torch.cat([label_a, label_b]).clone()
    if use_pseudo:  # enable after the classifier is calibrated
        conf, pred = (logits.detach() / temperature).softmax(-1).max(-1)
        fill = (labels < 0) & (conf > pseudo_threshold)
        labels[fill] = pred[fill]
    mask = labels >= 0
    loss_id = (F.cross_entropy(logits[mask], labels[mask])
               if mask.any() else logits.sum() * 0)

    return loss_score + lam * loss_id, loss_score.detach(), loss_id.detach()