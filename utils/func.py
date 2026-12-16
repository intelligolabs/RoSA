import torch


def longclip_pos_embeddings(model, new_max_token: int, keep_len: int = 20):
    """Extend the CLIP text positional embeddings to new_max_token positions (Long-CLIP).

    The first keep_len positions are kept, every following pair of positions is
    linearly interpolated into 4, and the last 4 positions are extrapolated.
    """
    text_model = model.text_model
    pos_embeddings_pre = text_model.embeddings.position_embedding.weight  # [orig_len, dim]
    length, dim = pos_embeddings_pre.shape

    max_len = 4 * length - 3 * keep_len
    if new_max_token > max_len:
        raise ValueError(
            f"new_max_token ({new_max_token}) > max supported ({max_len}) for orig_len={length}, keep_len={keep_len}"
        )

    pos_new = torch.zeros([new_max_token, dim],
                          dtype=pos_embeddings_pre.dtype,
                          device=pos_embeddings_pre.device)

    # keep the first keep_len positions
    upto = min(keep_len, new_max_token)
    if upto > 0:
        pos_new[:upto] = pos_embeddings_pre[:upto]

    # interpolate each following pair of positions into 4
    write_ptr = keep_len
    steps = max(0, length - 1 - keep_len)
    for i in range(steps):
        a = pos_embeddings_pre[keep_len + i]
        b = pos_embeddings_pre[keep_len + i + 1]
        slots = [
            a,
            (3 * a + 1 * b) / 4,
            (2 * a + 2 * b) / 4,
            (1 * a + 3 * b) / 4,
        ]
        for s in slots:
            if write_ptr < new_max_token:
                pos_new[write_ptr] = s
                write_ptr += 1

    # extrapolate the last 4 positions from the last two original ones
    delta_extrap = (pos_embeddings_pre[length - 1] - pos_embeddings_pre[length - 2])
    tail = [
        pos_embeddings_pre[length - 1] + 0 * delta_extrap / 4,
        pos_embeddings_pre[length - 1] + 1 * delta_extrap / 4,
        pos_embeddings_pre[length - 1] + 2 * delta_extrap / 4,
        pos_embeddings_pre[length - 1] + 3 * delta_extrap / 4,
    ]
    for s in tail:
        if write_ptr < new_max_token:
            pos_new[write_ptr] = s
            write_ptr += 1
        else:
            break

    text_model.embeddings.position_embedding.weight = torch.nn.Parameter(pos_new)
    new_position_ids = torch.arange(0, new_max_token, device=pos_new.device).unsqueeze(0)
    if hasattr(text_model.embeddings, 'position_ids'):
        text_model.embeddings.position_ids = new_position_ids
    else:
        text_model.embeddings.register_buffer('position_ids', new_position_ids)


def batch_align(fabric, x: torch.Tensor) -> torch.Tensor:
    """Gather x from all processes into one batch: [world_size * batch, ...]."""
    y = fabric.all_gather(x, sync_grads=True).contiguous()
    if y.dim() >= 3:
        y = y.view(y.shape[0] * y.shape[1], *y.shape[2:])
    return y


def print_trainable_parameters(fabric, model: torch.nn.Module):
    trainable_params = 0
    all_param = 0
    for _, p in model.named_parameters():
        all_param += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()
    fabric.print(
        f"trainable params: {trainable_params} || all params: {all_param} "
        f"|| trainable%: {100 * trainable_params / all_param:.2f}"
    )
