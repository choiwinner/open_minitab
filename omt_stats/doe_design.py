"""실험 계획법(DOE) 설계 엔진.

pyDOE2 / pyDOE3 / Minitab 의 설계 방식을 참조하여, 외부 의존성 없이 numpy/scipy 만으로 구현했습니다.

지원 설계
- 2수준 완전요인 (Full Factorial 2^k)
- 3수준 완전요인 (Full Factorial 3^k)
- 2수준 부분요인 (Fractional Factorial 2^(k-p), 해상도 계산 + 교락(Alias) 구조 계산)
- Plackett-Burman (12/20/24 런)
- 중심합성설계 CCD (면중심 CCF / 외접 CCC / 내접 CCI)
- Box-Behnken (k=3~5)
- 라틴 하이퍼큐브 (공간 충전 설계, 컴퓨터 시뮬레이션·초기 탐색용)

공통 기능: 반복(Replicate), 중심점, 블록화(Block), 랜덤화(Randomize), 검출력 진단, 실험 계획표/절차서 생성
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from math import comb
import re

import numpy as np
import pandas as pd
from scipy import stats

FACTOR_LETTERS = "ABCDEFGH"

# ---------------------------------------------------------------------------
# 1. 기본 설계 생성기
# ---------------------------------------------------------------------------


def full_factorial_2(k: int) -> np.ndarray:
    """2^k 완전요인 (Yates 표준 순서: 첫 인자가 가장 빠르게 변함)."""
    rows = np.array(list(product([-1.0, 1.0], repeat=k)))
    return rows[:, ::-1].copy()


def full_factorial_3(k: int) -> np.ndarray:
    """3^k 완전요인 (-1, 0, +1)."""
    rows = np.array(list(product([-1.0, 0.0, 1.0], repeat=k)))
    return rows[:, ::-1].copy()


def _parse_generators(gen: str) -> tuple[list[list[int]], int]:
    """'a b c abc' 형태의 생성자 문자열을 (열별 기본문자 인덱스 리스트, 기본인자 수)로 변환."""
    tokens = gen.lower().split()
    n_base = sum(1 for t in tokens if len(t) == 1)
    cols = [[ord(ch) - 97 for ch in t] for t in tokens]
    return cols, n_base


def fracfact(gen: str) -> np.ndarray:
    """pyDOE2 의 fracfact 와 같은 방식의 부분요인 설계 생성 (예: 'a b c abc')."""
    cols, n_base = _parse_generators(gen)
    base = full_factorial_2(n_base)
    out = np.ones((base.shape[0], len(cols)))
    for j, letters in enumerate(cols):
        for li in letters:
            out[:, j] *= base[:, li]
    return out


# 해상도가 가장 높은 표준 생성자 카탈로그 (Box-Hunter-Hunter / Minitab 표 기준)
FRACTION_CATALOG: dict[int, dict[int, str]] = {
    3: {4: "a b ab"},
    4: {8: "a b c abc"},
    5: {16: "a b c d abcd", 8: "a b c ab ac"},
    6: {32: "a b c d e abcde", 16: "a b c d abc bcd", 8: "a b c ab ac bc"},
    7: {64: "a b c d e f abcdef", 32: "a b c d e abcd abde",
        16: "a b c d abc bcd acd", 8: "a b c ab ac bc abc"},
    8: {64: "a b c d e f abcd abef", 32: "a b c d e abc abd bcde",
        16: "a b c d bcd acd abc abd"},
}

PB_FIRST_ROWS = {
    12: "++-+++---+-",
    20: "++--++++-+-+----++-",
    24: "+++++-+-++--++--+-+----",
}


def plackett_burman(k: int, n_runs: int | None = None) -> np.ndarray:
    """Plackett-Burman 스크리닝 설계 (k <= N-1)."""
    if n_runs is None:
        n_runs = next(n for n in sorted(PB_FIRST_ROWS) if n - 1 >= k)
    row = np.array([1.0 if c == "+" else -1.0 for c in PB_FIRST_ROWS[n_runs]])
    mat = [np.roll(row, i) for i in range(n_runs - 1)]
    mat.append(-np.ones(n_runs - 1))
    return np.array(mat)[:, :k]


def ccd_points(k: int, kind: str = "ccf") -> tuple[np.ndarray, np.ndarray, float]:
    """중심합성설계의 (큐브점, 축점, alpha) 반환. kind: ccf(면중심) / ccc(외접) / cci(내접)."""
    if k <= 4:
        cube = full_factorial_2(k)
    elif k == 5:
        cube = fracfact("a b c d abcd")
    else:
        cube = fracfact("a b c d e abcde")
    n_cube = cube.shape[0]
    alpha = 1.0 if kind == "ccf" else float(n_cube ** 0.25)
    axial = []
    for i in range(k):
        for s in (-1.0, 1.0):
            p = np.zeros(k)
            p[i] = s * alpha
            axial.append(p)
    axial = np.array(axial)
    if kind == "cci":  # 모든 점을 [-1, 1] 안으로 축소 (축점이 ±1)
        cube = cube / alpha
        axial = axial / alpha
    return cube, axial, alpha


def box_behnken_points(k: int) -> np.ndarray:
    """Box-Behnken: 모든 인자 쌍에 대해 2^2 요인 + 나머지 인자는 0."""
    pts = []
    for i, j in combinations(range(k), 2):
        for a, b in product([-1.0, 1.0], repeat=2):
            p = np.zeros(k)
            p[i], p[j] = a, b
            pts.append(p)
    return np.array(pts)


def latin_hypercube(k: int, n: int, seed: int = 0) -> np.ndarray:
    """라틴 하이퍼큐브 (scipy.stats.qmc, 중심 편차 최적화)."""
    from scipy.stats import qmc
    sampler = qmc.LatinHypercube(d=k, seed=seed, optimization="random-cd")
    return 2.0 * sampler.random(n) - 1.0


# ---------------------------------------------------------------------------
# 2. 교락(Alias) 구조 / 해상도
# ---------------------------------------------------------------------------


def _letters_mask(cols: list[list[int]]) -> list[int]:
    masks = []
    for letters in cols:
        m = 0
        for li in letters:
            m ^= 1 << li
        masks.append(m)
    return masks


def alias_structure(gen: str, max_order: int = 2) -> dict:
    """부분요인 설계의 해상도, 정의 관계(defining relation), 교락 그룹을 계산합니다."""
    cols, _ = _parse_generators(gen)
    k = len(cols)
    masks = _letters_mask(cols)
    words = []
    for r in range(1, k + 1):
        for subset in combinations(range(k), r):
            m = 0
            for s in subset:
                m ^= masks[s]
            if m == 0:
                words.append("".join(FACTOR_LETTERS[s] for s in subset))
    resolution = min((len(w) for w in words), default=None)
    groups: dict[int, list[str]] = {}
    for r in range(1, max_order + 1):
        for subset in combinations(range(k), r):
            m = 0
            for s in subset:
                m ^= masks[s]
            groups.setdefault(m, []).append("".join(FACTOR_LETTERS[s] for s in subset))
    alias_groups = [g for g in groups.values() if len(g) > 1]
    return {"words": words, "resolution": resolution, "alias_groups": alias_groups}


def roman(n: int | None) -> str:
    return {3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}.get(n, str(n) if n else "-")


# ---------------------------------------------------------------------------
# 3. 블록화
# ---------------------------------------------------------------------------


def assign_blocks_2level_with_info(base: np.ndarray, n_blocks: int) -> tuple[np.ndarray | None, list[str]]:
    """2수준 설계를 n_blocks(2 또는 4)로 나누고, 블록과 교락된 2원 교호작용(2FI) 목록을 함께 반환합니다.

    주효과와는 절대 교락시키지 않으며, 2FI와 교락되지 않는 고차 교호작용을 우선 선택합니다.
    불가피하게 2FI와 교락되는 경우 해당 2FI 약어(예: 'AB') 목록을 반환하여 사용자에게 경고할 수 있게 합니다.
    """
    k = base.shape[1]
    n = base.shape[0]
    if n_blocks == 1:
        return np.zeros(n, dtype=int), []
    if n_blocks not in (2, 4) or n < 2 * n_blocks:
        return None, []

    main = [base[:, i] for i in range(k)]
    two_fi = [
        (f"{FACTOR_LETTERS[i]}{FACTOR_LETTERS[j]}", base[:, i] * base[:, j])
        for i, j in combinations(range(k), 2)
    ]

    def same(a, b):
        return np.allclose(a, b) or np.allclose(a, -b)

    def hit_2fi_names(col) -> list[str]:
        return [name for name, vec in two_fi if same(col, vec)]

    candidates = []
    for r in range(2, k + 1):
        for subset in combinations(range(k), r):
            col = np.prod(base[:, subset], axis=1)
            if any(same(col, m) for m in main):
                continue
            hits = hit_2fi_names(col)
            candidates.append((bool(hits), -r, col, hits))
    candidates.sort(key=lambda t: (t[0], t[1]))

    def ok(col):
        return not any(same(col, m) for m in main) and abs(col.sum()) < 1e-9

    valid = [(col, hits) for _, _, col, hits in candidates if ok(col)]
    if not valid:
        return None, []
    if n_blocks == 2:
        col0, hits0 = valid[0]
        return ((col0 + 1) / 2).astype(int), hits0

    # 4블록: (c1, c2, c1*c2) 모두 주효과 비교락 + 직교인 조합 중 2FI 교락 수가 가장 적은 쌍 선택
    best_pair = None
    best_hits: list[str] = []
    for i, (c1, h1) in enumerate(valid):
        for c2, h2 in valid[i + 1:]:
            if abs(np.dot(c1, c2)) < 1e-9:
                c12 = c1 * c2
                if ok(c12):
                    h12 = hit_2fi_names(c12)
                    merged = sorted(set(h1 + h2 + h12))
                    if best_pair is None or len(merged) < len(best_hits):
                        best_pair = (c1, c2)
                        best_hits = merged
                        if not best_hits:
                            break
        if best_pair is not None and not best_hits:
            break

    if best_pair is None:
        return None, []
    c1, c2 = best_pair
    return (((c1 + 1) / 2) * 2 + ((c2 + 1) / 2)).astype(int), best_hits


def assign_blocks_2level(base: np.ndarray, n_blocks: int) -> np.ndarray | None:
    """2수준 설계를 n_blocks(2 또는 4)로 나눕니다 (하위 호환 래퍼)."""
    blk_ids, _ = assign_blocks_2level_with_info(base, n_blocks)
    return blk_ids


# ---------------------------------------------------------------------------
# 4. 설계 후보(카탈로그)
# ---------------------------------------------------------------------------


@dataclass
class DesignOption:
    key: str              # 내부 식별자 (예: 'frac:16', 'ccd:ccf')
    name: str             # 쉬운 이름
    tech: str             # 전문 용어
    base_runs: int        # 반복·중심점 제외 기본 실험 수
    resolution: int | None = None
    levels: int = 2
    model: str = "main"   # 검출력 계산용 모형 (main / main2fi / quadratic)
    pros: str = ""
    cons: str = ""
    auto_center: int = 0
    recommended: bool = False


def available_designs(goal: str, k: int) -> list[DesignOption]:
    """목적과 인자 수에 맞는 설계 후보를 계산합니다.

    goal: screening(핵심 인자 찾기) / effects(주효과·교호작용 파악) /
          optimize(최적점 탐색, 반응표면) / explore(넓은 범위 탐색·시뮬레이션)
    """
    opts: list[DesignOption] = []

    def add_frac(run_priority: bool):
        for runs, gen in sorted(FRACTION_CATALOG.get(k, {}).items(), reverse=True):
            info = alias_structure(gen)
            res = info["resolution"]
            full = 2 ** k
            p = int(round(np.log2(full / runs)))
            model = "main2fi" if res and res >= 5 else "main"
            pros = {5: "주효과·2원 교호작용을 모두 깨끗하게 추정", 4: "주효과가 2원 교호작용과 섞이지 않음(실무 표준)",
                    3: "가장 적은 실험으로 핵심 인자 후보만 빠르게 선별"}.get(res, "")
            cons = {5: "", 4: "2원 교호작용끼리는 서로 섞임(교락)", 3: "주효과가 2원 교호작용과 섞일 수 있음 → 후속 확인 실험 필요"}.get(res, "")
            opts.append(DesignOption(
                key=f"frac:{runs}", name=f"부분요인 {runs}회 (전체 {full}회 중 1/{2 ** p})",
                tech=f"2^({k}-{p}) Fractional Factorial, 해상도 {roman(res)}",
                base_runs=runs, resolution=res, model=model, pros=pros, cons=cons, auto_center=3))

    def add_full2():
        if k <= 7:
            opts.append(DesignOption(
                key="full2", name=f"2수준 전체 조합 {2 ** k}회", tech=f"2^{k} Full Factorial",
                base_runs=2 ** k, resolution=99, model="main2fi",
                pros="모든 주효과와 모든 교호작용을 완벽히 분리", cons="인자가 많으면 실험 횟수가 급증", auto_center=3))

    def add_pb():
        n = next((n for n in sorted(PB_FIRST_ROWS) if n - 1 >= k), None)
        if n and k >= 4:
            opts.append(DesignOption(
                key=f"pb:{n}", name=f"Plackett-Burman {n}회", tech=f"Plackett-Burman {n}-run, 해상도 III",
                base_runs=n, resolution=3, model="main",
                pros="4의 배수 크기로 인자 수에 맞춰 최소 횟수 스크리닝", cons="교호작용은 주효과와 복잡하게 섞임(주효과만 볼 때 사용)", auto_center=3))

    def add_full3():
        if k <= 4:
            opts.append(DesignOption(
                key="full3", name=f"3수준 전체 조합 {3 ** k}회", tech=f"3^{k} Full Factorial",
                base_runs=3 ** k, levels=3, model="quadratic",
                pros="낮은·중간·높은 값을 모두 실험하여 곡선 효과까지 확인", cons="실험 횟수가 매우 빠르게 증가", auto_center=0))

    def add_ccd():
        if 2 <= k <= 6:
            cube = 2 ** k if k <= 4 else 2 ** (k - 1)
            runs = cube + 2 * k
            opts.append(DesignOption(
                key="ccd:ccf", name=f"중심합성 면중심형 (CCF) {runs}회", tech="Central Composite - Face Centered",
                base_runs=runs, levels=3, model="quadratic",
                pros="설정한 범위를 벗어나지 않아 안전하고 3수준만 필요", cons="회전 대칭성은 약간 떨어짐", auto_center=5))
            opts.append(DesignOption(
                key="ccd:ccc", name=f"중심합성 외접형 (CCC) {runs}회", tech="Central Composite - Circumscribed (rotatable)",
                base_runs=runs, levels=5, model="quadratic",
                pros="예측 정밀도가 가장 균일(회전가능)", cons="낮은/높은 값보다 더 바깥 조건(축점)을 실험해야 함", auto_center=5))
            opts.append(DesignOption(
                key="ccd:cci", name=f"중심합성 내접형 (CCI) {runs}회", tech="Central Composite - Inscribed",
                base_runs=runs, levels=5, model="quadratic",
                pros="입력한 낮은/높은 값이 실제 한계일 때 안전", cons="큐브점이 범위 안쪽으로 줄어 정보량이 약간 감소", auto_center=5))
        if 3 <= k <= 5:
            runs = 12 if k == 3 else (24 if k == 4 else 40)
            opts.append(DesignOption(
                key="bbd", name=f"Box-Behnken {runs}회", tech="Box-Behnken Design",
                base_runs=runs, levels=3, model="quadratic",
                pros="극단 조합(모든 인자가 동시에 최고·최저)을 피해 안전", cons="모서리 영역은 예측 불가", auto_center=3 if k < 5 else 5))

    def add_lhs():
        for mult in (5, 10, 15):
            n = mult * k
            opts.append(DesignOption(
                key=f"lhs:{n}", name=f"라틴 하이퍼큐브 {n}회", tech="Latin Hypercube Sampling (space-filling)",
                base_runs=n, levels=n, model="main",
                pros="범위 전체를 고르게 탐색, 비선형·복잡한 반응 탐색에 유리", cons="해석은 회귀모형/머신러닝 중심, 전통적 분산분석 해석은 제한적"))

    if goal == "screening":
        add_frac(True)
        add_pb()
        add_full2()
    elif goal == "effects":
        add_full2()
        add_frac(True)
        add_full3()
    elif goal == "optimize":
        add_ccd()
        add_full3()
    else:  # explore
        add_lhs()
        add_ccd()

    # 같은 key 중복 제거
    seen, uniq = set(), []
    for o in opts:
        if o.key not in seen:
            seen.add(o.key)
            uniq.append(o)
    return uniq


def recommend(options: list[DesignOption], max_runs: int | None) -> DesignOption | None:
    """예산(max_runs) 안에서 목적에 가장 적합한(목록 순서 우선, 해상도·정보량 높은) 후보를 추천합니다."""
    if not options:
        return None
    feasible = [o for o in options if max_runs is None or o.base_runs <= max_runs]
    pool = feasible or options
    if feasible:
        # screening/effects 는 해상도, 나머지는 목록 순서(교육적으로 안전한 순)를 우선
        if any(o.resolution for o in pool):
            best = max((o for o in pool if o.resolution), key=lambda o: (min(o.resolution, 5), -o.base_runs))
            return best
        return pool[0]
    return min(pool, key=lambda o: o.base_runs)


def default_center(option: DesignOption, k: int) -> int:
    return option.auto_center


def total_runs(option: DesignOption, reps: int, centers: int) -> int:
    c = option.auto_center if centers < 0 else centers
    if option.key.startswith("lhs"):
        return option.base_runs * max(1, reps)
    return option.base_runs * max(1, reps) + c


# ---------------------------------------------------------------------------
# 5. 설계표 생성
# ---------------------------------------------------------------------------


@dataclass
class Factor:
    name: str
    low: float
    high: float
    unit: str = ""

    @property
    def label(self) -> str:
        nm = re.sub(r"[\s,;]+", "_", self.name.strip()) or "인자"
        return f"{nm}({self.unit.strip()})" if self.unit.strip() else nm


@dataclass
class DesignResult:
    table: pd.DataFrame
    coded: np.ndarray
    factors: list[Factor]
    option: DesignOption
    meta: dict = field(default_factory=dict)


def _base_points(option: DesignOption, k: int, seed: int):
    """(큐브/기본 점, 축점 or None, 점 유형 배열) 반환. 점 유형: 1=큐브/요인, -1=축점."""
    key = option.key
    axial = None
    if key == "full2":
        base = full_factorial_2(k)
    elif key == "full3":
        base = full_factorial_3(k)
    elif key.startswith("frac:"):
        base = fracfact(FRACTION_CATALOG[k][int(key.split(":")[1])])
    elif key.startswith("pb:"):
        base = plackett_burman(k, int(key.split(":")[1]))
    elif key.startswith("ccd:"):
        base, axial, _ = ccd_points(k, key.split(":")[1])
    elif key == "bbd":
        base = box_behnken_points(k)
    elif key.startswith("lhs:"):
        base = latin_hypercube(k, int(key.split(":")[1]), seed)
    else:
        raise ValueError(f"알 수 없는 설계: {key}")
    return base, axial


def build_design(factors: list[Factor], option: DesignOption, reps: int = 1, centers: int = -1,
                 blocks: int = 1, randomize: bool = True, seed: int = 42, response: str = "결과Y",
                 include_coded: bool = False, decimals: int = 4) -> DesignResult:
    """설계 후보와 세부 옵션으로 최종 실험 계획표(DataFrame)를 만듭니다."""
    k = len(factors)
    reps = max(1, int(reps))
    n_center = option.auto_center if centers < 0 else int(centers)
    warnings: list[str] = []
    rng = np.random.default_rng(seed)

    base, axial = _base_points(option, k, seed)
    is_lhs = option.key.startswith("lhs:")
    is_ccd = option.key.startswith("ccd:")
    if is_lhs:
        n_center = 0

    records = []  # (replicate, block, pt_type, z-vector)
    n_blocks = 1

    if is_ccd:
        if blocks >= 2:
            n_blocks = 2
            if blocks > 2:
                warnings.append("중심합성설계는 2블록(큐브 블록 + 축점 블록)까지만 지원하여 2블록으로 조정했습니다.")
            if n_center < 2:
                n_center = 2
                warnings.append("블록당 최소 1개의 중심점을 위해 중심점을 2개로 늘렸습니다.")
        for r in range(1, reps + 1):
            for z in base:
                records.append((r, 1, 1, z))
            for z in axial:
                records.append((r, n_blocks, -1, z))
        for c in range(n_center):
            records.append((0, (c % n_blocks) + 1, 0, np.zeros(k)))
    else:
        block_ids = None
        if blocks > 1 and (option.key in ("full2",) or option.key.startswith("frac:")):
            block_ids, confounded_2fi = assign_blocks_2level_with_info(base, blocks)
            if block_ids is None:
                warnings.append("이 설계는 주효과를 훼손하지 않고 블록으로 나눌 수 없어 블록화를 적용하지 않았습니다.")
            elif confounded_2fi:
                pair_str = ", ".join(confounded_2fi[:8])
                warnings.append(
                    f"블록 분할({blocks}블록) 과정에서 2원 교호작용({pair_str})이 블록 효과와 교락되었습니다. "
                    "해석 시 해당 교호작용은 블록 변동과 분리되지 않으므로 주의하세요."
                )
        elif blocks > 1:
            warnings.append("선택한 설계 방식은 블록화를 지원하지 않아 블록을 나누지 않았습니다.")
        if block_ids is None:
            block_ids = np.zeros(base.shape[0], dtype=int)
        n_blocks = int(block_ids.max()) + 1
        for r in range(1, reps + 1):
            for z, b in zip(base, block_ids):
                records.append((r, int(b) + 1, 1, z))
        for c in range(n_center):
            records.append((0, (c % n_blocks) + 1, 0, np.zeros(k)))

    std_order = np.arange(1, len(records) + 1)
    order = list(range(len(records)))
    # 블록별로 묶고(블록 순서대로 실행), 블록 안에서는 랜덤화
    order.sort(key=lambda i: records[i][1])
    if randomize:
        out = []
        for b in sorted({records[i][1] for i in order}):
            idx = [i for i in order if records[i][1] == b]
            out.extend(rng.permutation(idx).tolist())
        order = out

    coded = np.array([records[i][3] for i in order], dtype=float)
    centers_v = np.array([(f.low + f.high) / 2 for f in factors])
    half = np.array([(f.high - f.low) / 2 for f in factors])
    actual = centers_v + coded * half

    table = pd.DataFrame({
        "실행순서(RunOrder)": np.arange(1, len(order) + 1),
        "표준순서(StdOrder)": [int(std_order[i]) for i in order],
        "블록(Block)": [records[i][1] for i in order],
        "반복(Replicate)": [records[i][0] for i in order],
        "점유형(PtType)": [records[i][2] for i in order],
    })
    if n_blocks == 1:
        table = table.drop(columns=["블록(Block)"])
    for j, f in enumerate(factors):
        table[f.label] = np.round(actual[:, j], decimals)
    if include_coded:
        for j, f in enumerate(factors):
            table[f"코드_{f.label}"] = np.round(coded[:, j], 4)
    resp = re.sub(r"[\s,;]+", "_", response.strip()) or "결과Y"
    table[resp] = ""

    pt_name = {1: "기본점", 0: "중심점", -1: "축점"}
    sets = []
    total = len(table)
    for i in range(total):
        row = table.iloc[i]
        setting = ", ".join(f"{f.label}={row[f.label]:g}" for f in factors)
        blk = f" · 블록{int(row['블록(Block)'])}" if n_blocks > 1 else ""
        tag = pt_name[int(row["점유형(PtType)"])]
        sets.append(f"[{i + 1}/{total}{blk} · {tag}] {setting} 로 설정 → 안정화 후 {resp} 측정·기록")
    table["작업지시"] = sets

    meta = {
        "n_runs": total, "n_blocks": n_blocks, "n_center": n_center, "reps": reps,
        "warnings": warnings, "response": resp, "seed": seed, "randomize": randomize,
    }
    if option.key.startswith("frac:"):
        meta["alias"] = alias_structure(FRACTION_CATALOG[k][int(option.key.split(":")[1])])
    if is_ccd and option.key.endswith("ccc"):
        meta["warnings"].append("외접형(CCC)은 일부 실험 조건이 입력한 낮은/높은 값보다 바깥에 놓입니다. 설비 한계를 먼저 확인하세요.")
        _, _, alpha = ccd_points(k, "ccc")
        meta["alpha"] = alpha
    return DesignResult(table=table, coded=coded, factors=factors, option=option, meta=meta)


# ---------------------------------------------------------------------------
# 6. 진단 (검출력)
# ---------------------------------------------------------------------------


def n_model_terms(option: DesignOption, k: int, n_runs: int) -> int:
    if option.model == "quadratic":
        return 1 + 2 * k + comb(k, 2)
    if option.model == "main2fi":
        return 1 + k + comb(k, 2)
    return 1 + k


def power_report(result: DesignResult, effect_sigma: float, alpha: float = 0.05) -> dict:
    """주효과 검출력과 (80% 검출력) 최소 검출 효과를 계산합니다.

    effect_sigma: 낮은값→높은값으로 바꿨을 때 변화량(효과)을 표준편차 σ의 몇 배로 볼지.
    """
    k = len(result.factors)
    n = len(result.table)
    terms = n_model_terms(result.option, k, n)
    # 중심점이 있으면 곡률 검정 항 1개 사용 (2수준 설계)
    if result.meta["n_center"] > 0 and result.option.model in ("main", "main2fi") and not result.option.key.startswith("lhs"):
        terms += 1
    terms += result.meta["n_blocks"] - 1
    df = n - terms
    ss = float(np.min(np.sum(result.coded ** 2, axis=0)))
    out = {"n": n, "terms": terms, "df": df, "ss": ss, "power": None, "mde": None}
    if df < 1 or ss <= 0:
        return out
    tcrit = stats.t.ppf(1 - alpha / 2, df)

    def pw(d):
        nc = d * np.sqrt(ss) / 2.0
        v = float(1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc))
        if np.isnan(v):  # 비중심 모수가 매우 큰 경우 정규 근사
            v = float(1 - stats.norm.cdf(tcrit - nc) + stats.norm.cdf(-tcrit - nc))
        return v

    out["power"] = pw(effect_sigma)
    lo, hi = 0.01, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if pw(mid) < 0.8:
            lo = mid
        else:
            hi = mid
    out["mde"] = hi
    return out


# ---------------------------------------------------------------------------
# 7. 설명서(실험 절차) 생성
# ---------------------------------------------------------------------------

GOAL_TEXT = {
    "screening": "수많은 후보 인자 중 결과에 영향이 큰 핵심 인자를 적은 실험으로 골라내기 (스크리닝)",
    "effects": "각 인자의 영향력과 인자 간 궁합(교호작용)을 정확히 파악하기",
    "optimize": "결과가 가장 좋은 최적 조건(곡선의 꼭짓점)을 찾기 (반응표면)",
    "explore": "범위가 넓거나 복잡한 반응을 고르게 탐색하기 (시뮬레이션·초기 탐색)",
}


def build_procedure_markdown(result: DesignResult, goal: str, project: str, opt_goal: str, target: float | None,
                             power: dict | None, effect_sigma: float) -> str:
    o = result.option
    m = result.meta
    f = result.factors
    resp = m["response"]
    goal_txt = {"max": "클수록 좋음", "min": "작을수록 좋음", "target": (f"목표값 {target:g} 에 가까울수록 좋음" if target is not None else "목표값에 가까울수록 좋음")}.get(opt_goal, "")
    L = []
    L.append(f"# 실험 계획서 — {project}\n")
    L.append("## 1. 실험 개요\n")
    L.append(f"- **실험 목적**: {GOAL_TEXT.get(goal, goal)}")
    L.append(f"- **측정할 결과(Y)**: {resp} ({goal_txt})")
    L.append(f"- **인자 수**: {len(f)}개 / **총 실험 횟수**: {m['n_runs']}회 (기본 {o.base_runs}회 × 반복 {m['reps']}회 + 중심점 {m['n_center']}회)")
    L.append(f"- **설계 방법**: {o.name} — {o.tech}")
    if m["n_blocks"] > 1:
        L.append(f"- **블록**: {m['n_blocks']}개 (장비·날짜·작업자 등 외부 변동 요인을 나누어 실험)")
    L.append(f"- **실행 순서**: {'무작위(랜덤화, 시드 ' + str(m['seed']) + ')' if m['randomize'] else '표준 순서 (랜덤화 안 함)'}\n")

    L.append("## 2. 실험 인자와 수준\n")
    L.append("| 인자 | 낮은 값(-1) | 중간 값(0) | 높은 값(+1) |")
    L.append("|---|---|---|---|")
    for x in f:
        L.append(f"| {x.label} | {x.low:g} | {(x.low + x.high) / 2:g} | {x.high:g} |")
    L.append("")

    L.append("## 3. 왜 이 설계인가요?\n")
    L.append(f"- 장점: {o.pros}")
    if o.cons:
        L.append(f"- 유의점: {o.cons}")
    if "alias" in m:
        a = m["alias"]
        L.append(f"- 해상도 {roman(a['resolution'])}: " + {
            3: "주효과가 2원 교호작용과 섞일 수 있으므로 핵심 인자를 고른 뒤 후속 실험으로 확인하세요.",
            4: "주효과는 2원 교호작용과 섞이지 않지만, 2원 교호작용끼리는 서로 섞입니다.",
            5: "주효과와 2원 교호작용이 모두 서로 섞이지 않습니다."}.get(a["resolution"], ""))
        letters = ", ".join(f"{FACTOR_LETTERS[i]}={x.label}" for i, x in enumerate(f))
        L.append(f"- 인자 약어: {letters}")
        if a["words"]:
            L.append(f"- 정의 관계(I=): {' = '.join(['I'] + a['words'][:8])}")
        if a["alias_groups"]:
            L.append("- 교락 그룹(함께 섞여 추정되는 효과들): " + " / ".join("+".join(g) for g in a["alias_groups"][:12]))
    if power:
        if power["power"] is not None:
            L.append(f"- 검출력: 표준편차(σ)의 {effect_sigma:g}배 효과를 검출할 확률은 약 **{power['power'] * 100:.0f}%**, "
                     f"80% 확률로 찾을 수 있는 최소 효과는 약 **σ의 {power['mde']:.2f}배** (오차 자유도 {power['df']}).")
        else:
            L.append("- 검출력: 오차 자유도가 부족해 계산할 수 없습니다. 반복 실험이나 중심점 추가를 권장합니다.")
    L.append("")

    L.append("## 4. 실험 진행 단계\n")
    steps = [
        "**준비** — 측정 장비를 교정하고, 측정 방법(시료 수, 측정 위치, 단위)을 한 가지로 통일합니다. 가능하면 같은 작업자·같은 원료 로트를 사용합니다.",
        "**조건 확인** — 2번 표의 모든 설정값을 설비에서 실제로 구현할 수 있는지 확인합니다."
        + (" (외접형은 범위 밖 조건 포함)" if o.key.endswith("ccc") else ""),
        f"**순서 지키기** — 계획표의 `실행순서(RunOrder)` 1번부터 차례대로 진행합니다. 순서를 임의로 바꾸면 시간 흐름·설비 상태 변화가 효과로 오인될 수 있습니다."
        + (" 블록이 있으면 블록 단위로 끝낸 뒤 다음 블록으로 넘어갑니다." if m["n_blocks"] > 1 else ""),
        "**조건 세팅** — `작업지시` 열의 설정값대로 인자를 맞추고, 값이 안정될 때까지 기다립니다. 같은 값이 연속되는 경우에도 가능하면 다시 세팅합니다(진짜 반복).",
        f"**측정·기록** — 결과를 `{resp}` 열에 숫자로 기록합니다. 이상 상황(장비 오류 등)은 따로 메모하고 임의로 값을 고치지 않습니다.",
        "**완료 확인** — 모든 행의 결과가 채워졌는지 확인하고, 결과가 채워진 CSV를 저장합니다.",
        "**분석** — 앱의 `DOE 결과 분석` 메뉴에서 이 CSV를 업로드하면 주효과·교호작용·곡선 효과와 최적 조건을 자동 분석합니다.",
    ]
    for i, s in enumerate(steps, 1):
        L.append(f"{i}. {s}")
    L.append("")

    L.append("## 5. CSV 열 설명\n")
    L.append("| 열 | 의미 |")
    L.append("|---|---|")
    L.append("| 실행순서(RunOrder) | 실제로 실험할 순서 |")
    L.append("| 표준순서(StdOrder) | 랜덤화 전 표준 순서 (분석 시 원래 설계 구조 추적용) |")
    if m["n_blocks"] > 1:
        L.append("| 블록(Block) | 같은 블록은 같은 조건(장비·날짜·작업자)에서 실험 |")
    L.append("| 반복(Replicate) | 반복 번호 (0 = 중심점) |")
    L.append("| 점유형(PtType) | 1=기본점, 0=중심점, -1=축점 |")
    L.append("| 인자 열 | 실제 단위의 설정값 |")
    L.append(f"| {resp} | 실험 후 직접 입력하는 결과값 (현재 비어 있음) |")
    L.append("| 작업지시 | 한 줄 요약 지시문 (분석 시 자동 제외) |\n")

    L.append("## 6. 용어 풀이\n")
    L.append("- **인자(Factor)**: 내가 바꿔볼 공정 조건 / **수준(Level)**: 테스트할 설정값")
    L.append("- **반복(Replicate)**: 같은 조건을 처음부터 다시 실험 → 우연 오차 크기를 알려줌")
    L.append("- **중심점**: 낮은·높은 값의 중간에서 하는 실험 → 곡선 효과 확인, 오차 추정")
    L.append("- **랜덤화**: 순서를 섞어 시간 흐름의 영향을 분산 / **블록화**: 통제 못 하는 변동(날짜, 장비)을 분리")
    L.append("- **교락(Alias)**: 적은 실험으로 줄이면서 서로 구분할 수 없게 섞인 효과 / **해상도**: 섞임 정도를 나타내는 등급(높을수록 좋음)\n")

    if m["warnings"]:
        L.append("## 7. 주의사항\n")
        for w in m["warnings"]:
            L.append(f"- {w}")
        L.append("")
    L.append("---")
    L.append("*설계 방식은 pyDOE2/pyDOE3, Minitab, JMP 의 표준 설계 이론(Box-Hunter, Plackett-Burman, Box-Behnken, CCD, Latin Hypercube)을 참조하여 구현했습니다.*")
    return "\n".join(L)


def analysis_ready_csv(df_up: pd.DataFrame) -> pd.DataFrame:
    """설계 CSV를 DOE 분석 입력 형태(인자들 + 마지막 Y)로 변환합니다 (메타·코드·작업지시 열 제거)."""
    meta_pat = re.compile(r"^(실행순서|표준순서|블록|반복|점유형|작업지시|코드_|run|stdorder|runorder|block|replicate|pttype)", re.I)
    keep = [c for c in df_up.columns if not meta_pat.match(str(c).strip())]
    out = df_up[keep].copy()
    return out
