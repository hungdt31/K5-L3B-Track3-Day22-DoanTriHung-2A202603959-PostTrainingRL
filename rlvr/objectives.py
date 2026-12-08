"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    count = len(values)
    if count <= 1:
        return 0.0
    mean = sum(values) / count
    variance = sum((v - mean) ** 2 for v in values) / (count - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương.")
    if not isinstance(scale, str) or scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc 'group', 'batch' hoặc 'none'.")
    if not _is_finite_number(eps) or float(eps) < 0.0:
        raise ValueError("eps phải là số hữu hạn không âm.")
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    vals: list[float] = []
    for r in rewards:
        if not _is_finite_number(r):
            raise ValueError("Mỗi phần tử trong rewards phải là số hữu hạn.")
        vals.append(float(r))

    total = len(vals)
    if total % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if total == 0:
        return [], 0.0

    eps_val = float(eps)
    batch_std = _sample_std(vals) if scale == "batch" else 0.0
    num_groups = total // G
    zero_std_count = 0
    advantages: list[float] = []

    for start in range(0, total, G):
        group = vals[start:start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        tracked_std = batch_std if scale == "batch" else std_g
        if tracked_std <= 1e-8:
            zero_std_count += 1

        if scale == "none":
            advantages.extend(float(r - mean_g) for r in group)
        else:
            denom = tracked_std + eps_val
            if denom == 0.0:
                advantages.extend(0.0 for _ in group)
            else:
                advantages.extend(float((r - mean_g) / denom) for r in group)

    return advantages, float(zero_std_count / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or float(ratio) < 0.0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_number(eps_low) or float(eps_low) < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        eps_h = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or float(eps_high) < 0.0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        eps_h = float(eps_high)

    r = float(ratio)
    a = float(adv)
    eps_l = float(eps_low)
    clipped = min(max(r, 1.0 - eps_l), 1.0 + eps_h)
    loss = -min(r * a, clipped * a)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(loss_type, str) or loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")

    kept_rows: list[list[float]] = []
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for loss_val, mask_val in zip(row_loss, row_mask):
            if not _is_finite_number(loss_val):
                raise ValueError("Mỗi token loss phải là số hữu hạn.")
            if isinstance(mask_val, bool) or not isinstance(mask_val, int) or mask_val not in (0, 1):
                raise ValueError("Mỗi giá trị mask phải là int 0 hoặc 1.")
            if mask_val == 1:
                kept.append(float(loss_val))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        comp_means = [sum(row) / len(row) if row else 0.0 for row in kept_rows]
        return float(sum(comp_means) / len(comp_means))

    total_loss = sum(sum(row) for row in kept_rows)
    total_tokens = sum(len(row) for row in kept_rows)
    if total_tokens == 0:
        return 0.0
    return float(total_loss / total_tokens)
