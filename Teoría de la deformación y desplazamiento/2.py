import math
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ResultadoValidacion:
    nombre: str
    aprobado: bool
    detalle: str


def norm2(vec: List[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def mat_vec(mat: List[List[float]], vec: List[float]) -> List[float]:
    return [sum(mat[i][j] * vec[j] for j in range(len(vec))) for i in range(len(mat))]


def mat_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    n = len(a)
    m = len(b[0])
    p = len(b)
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(p))
    return out


def mat_sub(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_scale(s: float, a: List[List[float]]) -> List[List[float]]:
    return [[s * x for x in row] for row in a]


def mat_add(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def vec_add(u: List[float], v: List[float]) -> List[float]:
    return [x + y for x, y in zip(u, v)]


def frobenius_norm(mat: List[List[float]]) -> float:
    return math.sqrt(sum(x * x for row in mat for x in row))


def kappa_perp(vec: List[float], diff_mat: List[List[float]], eps: float = 1e-8) -> float:
    # kappa_perp(v) = ||(A^T - A^-1) v|| / (||v|| + eps)
    num = norm2(mat_vec(diff_mat, vec))
    den = norm2(vec) + eps
    return num / den


def validar_modelo(tol: float = 1e-2) -> Tuple[bool, List[ResultadoValidacion]]:
    checks: List[ResultadoValidacion] = []

    # Condiciones del caso de prueba de la seccion 4
    v0 = [1.0, 0.0]
    lambda0 = 0.5
    alpha = 0.2
    eps = 1e-8
    A = [
        [2.0, 0.0],
        [0.0, 1.0],
    ]
    # A es diagonal con entradas > 0, por lo que A^T = A y A^-1 = diag(1/2, 1)
    A_T = [row[:] for row in A]
    A_inv = [
        [0.5, 0.0],
        [0.0, 1.0],
    ]
    diff_esperada = [
        [1.5, 0.0],
        [0.0, 0.0],
    ]

    # 1. Validar A^T - A^-1
    diff_calc = mat_sub(A_T, A_inv)
    err_diff = frobenius_norm(mat_sub(diff_calc, diff_esperada))
    checks.append(
        ResultadoValidacion(
            "Diferencia matricial A^T - A^-1",
            err_diff <= tol,
            f"error={err_diff:.6f} (tol={tol})",
        )
    )

    # 2. Validar identidad Delta_perp = ||A^T - A^-1|| = 2 * ||Omega_A||
    omega_A = mat_scale(0.5, diff_calc)
    delta_perp = frobenius_norm(diff_calc)
    dos_omega = 2.0 * frobenius_norm(omega_A)
    err_delta = abs(delta_perp - dos_omega)
    checks.append(
        ResultadoValidacion(
            "Identidad Delta_perp == 2 * ||Omega_A||",
            err_delta <= tol,
            f"Delta_perp={delta_perp:.6f}, 2*||Omega_A||={dos_omega:.6f}",
        )
    )

    # 3. Validar Paso 0: Delta_perp = 1.5 y kappa_perp(v0) = 1.5
    k0 = kappa_perp(v0, diff_calc, eps=eps)
    ok_paso0 = abs(delta_perp - 1.5) <= tol and abs(k0 - 1.5) <= tol
    checks.append(
        ResultadoValidacion(
            "Paso 0 (Delta_perp=1.5, kappa_perp(v0)=1.5)",
            ok_paso0,
            f"Delta_perp={delta_perp:.4f}, kappa_perp(v0)={k0:.4f}",
        )
    )

    # 4. Validar Paso 1: v1 = A v0 + lambda0 * (A^T - A^-1) v0 = [2.75, 0]^T
    v1_calc = vec_add(mat_vec(A, v0), [lambda0 * x for x in mat_vec(diff_calc, v0)])
    v1_esperado = [2.75, 0.0]
    err_v1 = norm2([a - b for a, b in zip(v1_calc, v1_esperado)])
    checks.append(
        ResultadoValidacion(
            "Paso 1: v1 = [2.75, 0]^T",
            err_v1 <= tol,
            f"v1_calc={[round(x, 4) for x in v1_calc]}, esperado={v1_esperado}",
        )
    )

    # 5. Validar Paso 2: lambda1 = lambda0 * exp(-alpha * kappa_perp(v0)) ~ 0.370 y v2 ~ [7.026, 0]^T
    lambda1_calc = lambda0 * math.exp(-alpha * k0)
    v2_calc = vec_add(mat_vec(A, v1_calc), [lambda1_calc * x for x in mat_vec(diff_calc, v1_calc)])
    v2_esperado = [7.026, 0.0]
    err_l1 = abs(lambda1_calc - 0.370)
    err_v2 = norm2([a - b for a, b in zip(v2_calc, v2_esperado)])
    ok_paso2 = err_l1 <= tol and err_v2 <= tol
    checks.append(
        ResultadoValidacion(
            "Paso 2: lambda1 ~ 0.370 y v2 ~ [7.026, 0]^T",
            ok_paso2,
            f"lambda1={lambda1_calc:.4f}, v2_calc={[round(x, 4) for x in v2_calc]}",
        )
    )

    # 6. Validar equivalencia de la Tercera Ley (producto escalonado en 2 pasos) con v2
    m0 = mat_add(A, mat_scale(lambda0, diff_calc))
    m1 = mat_add(A, mat_scale(lambda1_calc, diff_calc))
    v2_prod = mat_vec(mat_mul(m1, m0), v0)
    err_prod = norm2([a - b for a, b in zip(v2_prod, v2_calc)])
    checks.append(
        ResultadoValidacion(
            "Coherencia producto escalonado (Tercera Ley) con iteracion",
            err_prod <= tol,
            f"error={err_prod:.6f}",
        )
    )

    # 7. Validar no-finitud / estabilidad numerica en simulacion extendida (n=20 pasos)
    v_curr = v0[:]
    k_prev = k0
    estable = True
    for step in range(1, 21):
        lam = lambda0 * math.exp(-alpha * k_prev)
        v_next = vec_add(mat_vec(A, v_curr), [lam * x for x in mat_vec(diff_calc, v_curr)])
        if any(math.isnan(x) or math.isinf(x) for x in v_next):
            estable = False
            break
        k_prev = kappa_perp(v_curr, diff_calc, eps=eps)
        v_curr = v_next

    checks.append(
        ResultadoValidacion(
            "Estabilidad numerica sin NaN/Inf (20 iteraciones)",
            estable,
            f"v_20={[round(x, 4) for x in v_curr]}",
        )
    )

    aprobado_global = all(c.aprobado for c in checks)
    return aprobado_global, checks


def main() -> None:
    aprobado, checks = validar_modelo(tol=1e-2)
    print("=== VALIDACION COMPUTACIONAL DEL MODELO ===")
    for c in checks:
        estado = "OK" if c.aprobado else "FALLO"
        print(f"[{estado}] {c.nombre}: {c.detalle}")
    print("-" * 45)
    print("aprobado" if aprobado else "suspendido")


if __name__ == "__main__":
    main()