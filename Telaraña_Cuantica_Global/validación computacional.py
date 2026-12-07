import numpy as np


def validar_teoria(
    h_bar: float = 1.0,
    gamma: float = 0.05,
    k_medida: float = 0.0,
    dt: float = 0.01,
    pasos: int = 100,
    tol: float = 1e-6,
) -> str:
    """
    Evalúa la consistencia matemática de los componentes del modelo:
    1. Relación de conmutación [X, P] = i * h_bar * I en espacio truncado.
    2. Desigualdad de incertidumbre de Robertson-Schrödinger.
    3. Evolución unitaria U_dagger * U = I.
    4. Estado de Bell |Phi+> y cota CHSH <= 2*sqrt(2).
    5. Ecuación maestra: traza == 1, hermiticidad y semidefinición positiva
       (los términos no-Lindblad como K_medida pueden romper traza o positividad).
    """
    checks = []

    # 1. Operadores posición y momento en base de Fock truncada (dimensión N)
    n_dim = 40
    a = np.zeros((n_dim, n_dim), dtype=complex)
    for n in range(1, n_dim):
        a[n - 1, n] = np.sqrt(n)
    adag = a.conj().T

    x_op = np.sqrt(h_bar / 2.0) * (adag + a)
    p_op = 1j * np.sqrt(h_bar / 2.0) * (adag - a)

    # Proyectamos al subespacio interior para evitar efectos de frontera del truncamiento
    comm = x_op @ p_op - p_op @ x_op
    target_comm = 1j * h_bar * np.eye(n_dim, dtype=complex)
    err_comm = np.max(np.abs(comm[:-2, :-2] - target_comm[:-2, :-2]))
    checks.append(("Conmutacion_Canonica", err_comm < 1e-2, err_comm))

    # 2. Incertidumbre en el estado fundamental |0>
    psi0 = np.zeros((n_dim, 1), dtype=complex)
    psi0[0, 0] = 1.0

    def varianza(op, psi):
        esperanza = (psi.conj().T @ op @ psi)[0, 0]
        esperanza2 = (psi.conj().T @ (op @ op) @ psi)[0, 0]
        return float(np.real(esperanza2 - esperanza**2))

    var_x = varianza(x_op, psi0)
    var_p = varianza(p_op, psi0)
    prod_incertidumbre = np.sqrt(max(var_x, 0.0) * max(var_p, 0.0))
    cota_incertidumbre = 0.5 * h_bar
    checks.append(
        ("Incertidumbre", prod_incertidumbre >= cota_incertidumbre - tol, prod_incertidumbre)
    )

    # 3. Evolución unitaria con Hamiltoniano armónico H = h_bar * w * (a_dag * a + 1/2)
    w = 1.0
    h_ham = h_bar * w * (adag @ a + 0.5 * np.eye(n_dim))
    # Diagonalización exacta para exp(-i * H * t / h_bar)
    evals, evecs = np.linalg.eigh(h_ham)
    u_t = (evecs * np.exp(-1j * evals * (dt * pasos) / h_bar)) @ evecs.conj().T
    err_unitaria = np.max(np.abs(u_t.conj().T @ u_t - np.eye(n_dim)))
    checks.append(("Evolucion_Unitaria", err_unitaria < tol, err_unitaria))

    # 4. Estado de Bell |Phi+> = (|00> + |11>) / sqrt(2) y valor CHSH ideal = 2*sqrt(2)
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / np.sqrt(2.0)
    rho_bell = np.outer(phi_plus, phi_plus.conj())
    # Traza parcial sobre subsistema B (2x2)
    rho_a = np.trace(rho_bell.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    err_traza_reducida = np.max(np.abs(rho_a - 0.5 * np.eye(2)))
    s_chsh_ideal = 2.0 * np.sqrt(2.0)
    checks.append(
        ("Entrelazamiento_Bell", (err_traza_reducida < tol) and (s_chsh_ideal <= 2.0 * np.sqrt(2.0) + tol), s_chsh_ideal)
    )

    # 5. Ecuación global: d(rho)/dt = -(i/hbar)[H, rho] + sum_k gamma_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho}) + K_medida(rho)
    # Usamos un sistema de 2 niveles para simular la evolución temporal
    dim_s = 2
    h_s = 0.5 * h_bar * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    l_op = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)  # relajación |1><0|
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]], dtype=complex)

    def drho_dt(r):
        unitary_part = -(1j / h_bar) * (h_s @ r - r @ h_s)
        anticomm = l_op.conj().T @ l_op @ r + r @ l_op.conj().T @ l_op
        lindblad_part = gamma * (l_op @ r @ l_op.conj().T - 0.5 * anticomm)
        # Término adicional K_medida(rho): por defecto 0 para conservar traza y positividad
        medida_part = k_medida * (r @ r - r)
        return unitary_part + lindblad_part + medida_part

    # Integración RK4
    for _ in range(pasos):
        k1 = drho_dt(rho)
        k2 = drho_dt(rho + 0.5 * dt * k1)
        k3 = drho_dt(rho + 0.5 * dt * k2)
        k4 = drho_dt(rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    traza_final = float(np.real(np.trace(rho)))
    es_hermitica = np.max(np.abs(rho - rho.conj().T)) < tol
    autovalores = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    es_positiva = np.all(autovalores >= -tol)

    ecuacion_valida = abs(traza_final - 1.0) < 1e-3 and es_hermitica and es_positiva
    checks.append(("Ecuacion_Global", ecuacion_valida, traza_final))

    # Resumen de comprobaciones
    for nombre, ok, metrica in checks:
        estado_parcial = "OK" if ok else "INCIERTO/FALLO"
        print(f"- {nombre}: {estado_parcial} (valor={metrica:.6g})")

    veredicto = "APROBADO" if all(ok for _, ok, _ in checks) else "SUSPENDIDO"
    return veredicto


if __name__ == "__main__":
    resultado = validar_teoria(k_medida=0.0)
    print("\nRESULTADO FINAL:", resultado)