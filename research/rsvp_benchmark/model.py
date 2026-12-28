"""Matched retrieval baselines. Neural variants train with fixed visual targets."""

import time

import numpy as np


def score_ranks(scores, correct):
    true = scores[np.arange(len(correct)), correct]
    larger = (scores > true[:, None]).sum(axis=1)
    tied = (scores == true[:, None]) & (np.arange(scores.shape[1])[None, :] < correct[:, None])
    return 1 + larger + tied.sum(axis=1)


def metrics(scores, correct):
    rank = score_ranks(scores, correct)
    return {"top1": float(np.mean(rank == 1)), "top5": float(np.mean(rank <= 5)),
            "mrr": float(np.mean(1 / rank))}


def symmetric_alignment(logits, image_ids):
    from torch.nn import functional as F

    positives = image_ids[:, None].eq(image_ids[None, :])
    target = positives / positives.sum(dim=1, keepdim=True)
    return -.5 * ((target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                  + (target * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean())


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def ridge(train, train_v, val, val_v, val_ids, test, test_v, config):
    train, val, test = (x.reshape(len(x), -1).astype(np.float64) for x in (train, val, test))
    visual_mean = train_v.mean(axis=0, dtype=np.float64)
    gram = train.T @ train / len(train)
    cross = train.T @ (train_v - visual_mean) / len(train)
    values, vectors = np.linalg.eigh(gram)
    cross = vectors.T @ cross
    best = None
    for alpha in config["ridge_alphas"]:
        weights = vectors @ (cross / (np.maximum(values, 0)[:, None] + alpha))
        validation = metrics(normalize(val @ weights + visual_mean) @ val_v.T, val_ids)
        if best is None or validation["mrr"] > best[0]["mrr"]:
            best = validation, alpha, weights
    validation, alpha, weights = best
    scores = normalize(test @ weights + visual_mean) @ test_v.T
    return scores, dict(alpha=alpha, validation=validation, parameters=int(weights.size))


def encoding_controls(train, val, test, fit, validation, evaluation, reference, gallery,
                      val_inverse, test_targets, config):
    """Compare a common target prototype with its oracle neighbor subtraction."""
    fit_vectors = reference[np.column_stack((fit.previous, fit.ids, fit.following))]
    center = fit_vectors.reshape(-1, fit_vectors.shape[-1]).mean(axis=0)
    centered = (fit_vectors - center).reshape(-1, fit_vectors.shape[-1])
    _, eig = np.linalg.eigh(centered.T @ centered)
    projection = eig[:, -32:]
    design = ((fit_vectors - center) @ projection).reshape(len(train), -1)
    x = train.reshape(len(train), -1)
    mean = x.mean(axis=0)
    gram = design.T @ design / len(design)
    cross = design.T @ (x - mean) / len(design)

    def score(query, prototypes):
        return query @ prototypes.T - .5*(prototypes**2).sum(axis=1)

    val_query = val.reshape(len(val), -1) - mean
    val_vectors = (gallery - center) @ projection
    test_vectors = (test_targets - center) @ projection
    best = None
    for alpha in config["ridge_alphas"]:
        weights = np.linalg.solve(gram + alpha*np.eye(len(gram)), cross).astype(np.float32)
        previous, target, following = np.split(weights, 3)
        val_scores = score(val_query, val_vectors @ target)
        performance = metrics(val_scores, val_inverse)
        if best is None or performance["mrr"] > best[0]["mrr"]:
            best = performance, alpha, previous, target, following
    performance, alpha, previous, target, following = best
    query = test.reshape(len(test), -1) - mean
    prototypes = test_vectors @ target
    oracle_query = query - test_vectors[evaluation.previous] @ previous - test_vectors[evaluation.following] @ following
    oracle_val = (
        val_query
        - ((reference[validation.previous] - center) @ projection) @ previous
        - ((reference[validation.following] - center) @ projection) @ following
    )
    common = dict(alpha=alpha, parameters=int(previous.size + target.size + following.size))
    return {"prototype": (score(query, prototypes), dict(**common, validation=performance)),
            "oracle_neighbor": (score(oracle_query, prototypes),
                                dict(**common, validation=metrics(score(oracle_val, val_vectors @ target), val_inverse)))}


def encoder(method, channels, samples, outputs, *, deterministic_pooling=False):
    import torch
    from torch import nn

    if method == "temporal_cnn":
        class FixedAveragePool1d(nn.Module):
            def __init__(self, length, bins):
                super().__init__()
                weights = torch.zeros(length, bins)
                for i in range(bins):
                    start = i*length//bins
                    stop = ((i+1)*length + bins-1)//bins
                    weights[start:stop, i] = 1/(stop-start)
                self.register_buffer("weights", weights)

            def forward(self, value):
                return value @ self.weights

        pool = FixedAveragePool1d(samples, 8) if deterministic_pooling else nn.AdaptiveAvgPool1d(8)
        return nn.Sequential(nn.Conv1d(channels, 96, 9, padding=4), nn.BatchNorm1d(96), nn.GELU(),
                             nn.Conv1d(96, 96, 9, padding=4), nn.BatchNorm1d(96), nn.GELU(),
                             pool, nn.Flatten(), nn.Linear(96*8, outputs))
    if method not in {"nice_adapted", "atm_adapted"}:
        raise ValueError(f"Unknown method: {method}")

    class SpatialTemporalEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.channel_encoder = (
                nn.Sequential(
                    nn.Linear(samples, samples),
                    nn.TransformerEncoderLayer(
                        d_model=samples, nhead=4, dim_feedforward=2*samples,
                        dropout=.1, activation="gelu", batch_first=True),
                    nn.LayerNorm(samples),
                )
                if method == "atm_adapted" else nn.Identity()
            )
            # Original geometry: 25, 51, 5 samples at 250 Hz and 63 channels.
            # This adaptation uses 10, 20, 2 samples at 100 Hz and the selected montage.
            self.patch = nn.Sequential(
                nn.Conv2d(1, 40, (1, 10)), nn.AvgPool2d((1, 20), (1, 2)), nn.BatchNorm2d(40),
                nn.ELU(), nn.Conv2d(40, 40, (channels, 1)), nn.BatchNorm2d(40), nn.ELU(),
                nn.Dropout(.5), nn.Conv2d(40, 40, 1))
            patches = (samples - 10 + 1 - 20) // 2 + 1
            self.project = nn.Linear(40*patches, outputs)
            self.residual = nn.Sequential(nn.GELU(), nn.Linear(outputs, outputs), nn.Dropout(.5))
            self.norm = nn.LayerNorm(outputs)

        def forward(self, x):
            features = self.patch(self.channel_encoder(x)[:, None]).flatten(1)
            projected = self.project(features)
            return self.norm(projected + self.residual(projected))

    return SpatialTemporalEncoder()


def contrastive(method, train, train_v, train_ids, val, val_v, val_ids, test, test_v, config, seed, log,
                encoder_factory=None):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    device = torch.device(config["device"])
    model = (encoder(method, *train.shape[1:], train_v.shape[1])
             if encoder_factory is None else encoder_factory()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=.01)
    train, train_v, train_ids, val, val_v, test, test_v = (
        torch.from_numpy(np.ascontiguousarray(array)).to(device)
        for array in (train, train_v, train_ids, val, val_v, test, test_v))
    random = np.random.default_rng(seed)
    batch = config["batch_size"]

    def predict(inputs, gallery):
        model.eval()
        with torch.inference_mode():
            return torch.cat([F.normalize(model(chunk), dim=-1) @ gallery.T
                              for chunk in inputs.split(batch)]).cpu().numpy()

    best = None
    for epoch in range(1, config["epochs"] + 1):
        started = time.perf_counter()
        model.train()
        epoch_loss = []
        for indices in torch.from_numpy(random.permutation(len(train))).to(device).split(batch):
            if len(indices) == 1:
                continue
            prediction = F.normalize(model(train[indices]), dim=-1)
            logits = config["logit_scale"] * prediction @ train_v[indices].T
            loss = symmetric_alignment(logits, train_ids[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.detach())
        validation = metrics(predict(val, val_v), val_ids)
        loss = float(torch.stack(epoch_loss).mean().cpu())
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite loss at epoch {epoch}")
        log(dict(epoch=epoch, seconds=time.perf_counter()-started, loss=loss, validation=validation))
        if best is None or validation["mrr"] > best[0]["mrr"]:
            best = validation, epoch, {key: value.detach().cpu().clone()
                                        for key, value in model.state_dict().items()}
    validation, epoch, state = best
    model.load_state_dict(state)
    return predict(test, test_v), dict(best_epoch=epoch, validation=validation,
                                      parameters=sum(p.numel() for p in model.parameters()))
