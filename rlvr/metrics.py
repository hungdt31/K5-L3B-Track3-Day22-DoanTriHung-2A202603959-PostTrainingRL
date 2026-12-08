"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int.")

    keys_a = set(a.keys())
    if not keys_a or keys_a != set(b.keys()) or keys_a != set(families.keys()):
        raise ValueError("a, b và families phải cùng tập ID khác rỗng.")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for task_id in keys_a:
        if not _is_nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        fam = families[task_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong families phải là str khác rỗng.")
        by_family[fam].append((task_id, float(val_a) - float(val_b)))

    grouped_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family):
        pairs = sorted(by_family[fam], key=lambda item: item[0])
        deltas = [delta for _, delta in pairs]
        grouped_deltas.append(deltas)
        all_deltas.extend(deltas)

    total = len(all_deltas)
    point = sum(all_deltas) / total

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in grouped_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = min(iters - 1, math.ceil(0.975 * iters) - 1)
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_block(block_rows: list[dict], pair_stats: list[tuple[int, int, int]],
                     ks: list[int]) -> dict[str, float]:
    num_rows = len(block_rows)
    num_ids = len(pair_stats)
    result: dict[str, float] = {}
    for k in ks:
        result[f"pass_at_{k}"] = sum(pass_at_k(n, c, k) for n, c, _ in pair_stats) / num_ids
    result["greedy_accuracy"] = sum(g for _, _, g in pair_stats) / num_ids
    result["format_rate"] = sum(1.0 if row["formatted"] else 0.0 for row in block_rows) / num_rows
    result["truncation_rate"] = sum(1.0 if row["truncated"] else 0.0 for row in block_rows) / num_rows
    result["mean_length"] = sum(row["length"] for row in block_rows) / num_rows
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy các int dương duy nhất.")
    try:
        ks = list(k_list)
    except TypeError as err:
        raise ValueError("k_list phải duyệt được.") from err
    if not all(_is_strict_int(k) and k >= 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải chứa các int dương duy nhất.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not rows:
        return {}

    required_keys = (
        "checkpoint", "family", "id", "sample_idx",
        "greedy", "formatted", "truncated", "correct", "length",
    )

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        for key in required_keys:
            if key not in row:
                raise ValueError(f"Thiếu khóa bắt buộc: {key}")

        ckpt = row["checkpoint"]
        fam = row["family"]
        task_id = row["id"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        formatted = row["formatted"]
        truncated = row["truncated"]
        correct = row["correct"]
        length = row["length"]

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        by_checkpoint[ckpt].append(row)
        by_pair[(ckpt, task_id)].append(row)

    # Validate each (checkpoint, id) pair and precompute (n_sampled, c_sampled, greedy_correct)
    ckpt_pair_stats: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    ckpt_fam_pair_stats: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
    ckpt_fam_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for (ckpt, task_id), pair_rows in by_pair.items():
        families_seen = {r["family"] for r in pair_rows}
        if len(families_seen) != 1:
            raise ValueError(f"Cặp ({ckpt}, {task_id}) có nhiều hơn một family.")
        fam = next(iter(families_seen))

        sample_indices = [r["sample_idx"] for r in pair_rows]
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError(f"Trùng sample_idx trong cặp ({ckpt}, {task_id}).")

        sampled = [r for r in pair_rows if not r["greedy"]]
        greedies = [r for r in pair_rows if r["greedy"]]
        if len(sampled) < 1 or len(greedies) != 1:
            raise ValueError(f"Cặp ({ckpt}, {task_id}) cần ít nhất 1 mẫu thường và đúng 1 greedy.")
        if any(k > len(sampled) for k in ks):
            raise ValueError(f"k trong k_list vượt quá số mẫu thường của cặp ({ckpt}, {task_id}).")

        stat = (len(sampled), sum(r["correct"] for r in sampled), greedies[0]["correct"])
        ckpt_pair_stats[ckpt].append(stat)
        ckpt_fam_pair_stats[(ckpt, fam)].append(stat)
        ckpt_fam_rows[(ckpt, fam)].extend(pair_rows)

    output: dict[str, dict] = {}
    for ckpt in sorted(by_checkpoint):
        summary = _aggregate_block(by_checkpoint[ckpt], ckpt_pair_stats[ckpt], ks)
        families_in_ckpt = sorted({r["family"] for r in by_checkpoint[ckpt]})
        summary["by_family"] = {
            fam: _aggregate_block(
                ckpt_fam_rows[(ckpt, fam)],
                ckpt_fam_pair_stats[(ckpt, fam)],
                ks,
            )
            for fam in families_in_ckpt
        }
        output[ckpt] = summary

    return output
