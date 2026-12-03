import csv
import json
import math
from pathlib import Path


# Constantes físicas fundamentales (SI)
HBAR = 1.054571817e-34  # J*s
C = 2.99792458e8        # m/s
G = 6.67430e-11         # m^3 / (kg * s^2)
M_PLANCK = math.sqrt(HBAR * C / G)


def radio_schwarzschild(masa: float) -> float:
    return 2.0 * G * masa / (C**2)


def longitud_compton_reducida(masa: float) -> float:
    return HBAR / (masa * C)


def calcular_z_y_derivada(
    masa: float,
    s: complex,
    psi_0: complex = 120.0 + 30.0j,
    tau: complex = 1.5 + 0.0j,
    incluir_acoplamiento_qg: bool = True,
) -> tuple[complex, complex, float]:
    """
    Calcula:
    1) z_val: valor de la expresión cerrada.
    2) dz_ds: derivada compleja analítica respecto a s (manteniendo masa fija).
    3) razon_qg: cociente adimensional r_s / lambda_c = 2 * (m / m_planck)^2.
    """
    razon_qg = 2.0 * ((masa / M_PLANCK) ** 2) if incluir_acoplamiento_qg else 0.0

    # Denominador: D(s) = tau * (1 + 4096 * s^2 + i * razon_qg)
    # Derivada: D'(s) = tau * (8192 * s)
    # Para Z(s) = num / D(s) (con num constante respecto a s):
    # Z'(s) = -num * D'(s) / (D(s)^2)
    num = 3.0 * (psi_0 + 900.0)
    interno = 1.0 + 4096.0 * (s * s) + (1j * razon_qg)
    denominador = tau * interno

    if abs(denominador) < 1e-30:
        raise ZeroDivisionError("Denominador demasiado cercano a cero.")

    z_val = num / denominador
    d_prima = tau * (8192.0 * s)
    dz_ds = -num * d_prima / (denominador * denominador)
    return z_val, dz_ds, razon_qg


def derivada_numerica_compleja(
    masa: float,
    s: complex,
    psi_0: complex = 120.0 + 30.0j,
    tau: complex = 1.5 + 0.0j,
    incluir_acoplamiento_qg: bool = True,
    eps: float = 1e-7,
) -> complex:
    """Aproxima dZ/ds mediante diferencia centrada en el plano complejo."""
    z_mas, _, _ = calcular_z_y_derivada(
        masa, s + eps, psi_0=psi_0, tau=tau, incluir_acoplamiento_qg=incluir_acoplamiento_qg
    )
    z_menos, _, _ = calcular_z_y_derivada(
        masa, s - eps, psi_0=psi_0, tau=tau, incluir_acoplamiento_qg=incluir_acoplamiento_qg
    )
    return (z_mas - z_menos) / (2.0 * eps)


def ejecutar_pruebas_consistencia() -> None:
    """Comprueba automáticamente la derivada analítica y la simetría s <-> -s."""
    masa_prueba = 2.5e-7
    s_prueba = 0.25 - 0.12j

    z_anal, dz_anal, _ = calcular_z_y_derivada(masa_prueba, s_prueba)
    dz_num = derivada_numerica_compleja(masa_prueba, s_prueba)
    error_derivada = abs(dz_anal - dz_num) / max(abs(dz_anal), 1e-15)
    assert error_derivada < 1e-6, f"Error de derivada demasiado alto: {error_derivada}"

    z_pos, _, _ = calcular_z_y_derivada(masa_prueba, s_prueba)
    z_neg, _, _ = calcular_z_y_derivada(masa_prueba, -s_prueba)
    assert abs(z_pos - z_neg) < 1e-15, "Se esperaba paridad en s -> -s"


def evaluar_punto(
    masa: float,
    s: complex,
    psi_0: complex = 120.0 + 30.0j,
    tau: complex = 1.5 + 0.0j,
    min_mag: float = 1e-6,
    max_mag: float = 1e6,
    umbral_desviacion: float = 0.05,
) -> dict | None:
    """Evalúa un par (masa, s) y devuelve un registro si cumple filtros formales."""
    try:
        z_qg, dz_qg, razon_qg = calcular_z_y_derivada(
            masa, s, psi_0=psi_0, tau=tau, incluir_acoplamiento_qg=True
        )
        z_base, _, _ = calcular_z_y_derivada(
            masa, s, psi_0=psi_0, tau=tau, incluir_acoplamiento_qg=False
        )
    except ZeroDivisionError:
        return None

    valores = [z_qg.real, z_qg.imag, dz_qg.real, dz_qg.imag, z_base.real, z_base.imag]
    if not all(math.isfinite(v) for v in valores):
        return None

    mag = abs(z_qg)
    if not (min_mag < mag < max_mag):
        return None

    denom_base = abs(z_base)
    if denom_base < 1e-30:
        return None

    desviacion_relativa = abs(z_qg - z_base) / denom_base
    if desviacion_relativa <= umbral_desviacion:
        return None

    return {
        "masa_kg": masa,
        "masa_sobre_m_planck": masa / M_PLANCK,
        "s_real": s.real,
        "s_imag": s.imag,
        "razon_rs_lc": razon_qg,
        "desviacion_vs_base": desviacion_relativa,
        "z_real": z_qg.real,
        "z_imag": z_qg.imag,
        "dz_ds_real": dz_qg.real,
        "dz_ds_imag": dz_qg.imag,
    }


def buscar_candidatos(
    pasos_masa: int = 120,
    radios_s: tuple[float, ...] = (0.05, 0.15, 0.25, 0.40),
    pasos_angulo: int = 60,
    log_masa_min: float = -12.0,
    log_masa_max: float = 2.0,
) -> list[dict]:
    """Explora un grid logarítmico de masas y varios radios/ángulos de s."""
    hallazgos: list[dict] = []

    for i in range(pasos_masa):
        exponente = log_masa_min + (log_masa_max - log_masa_min) * i / max(pasos_masa - 1, 1)
        masa = 10.0**exponente

        for radio in radios_s:
            for j in range(pasos_angulo):
                angulo = 2.0 * math.pi * j / pasos_angulo
                s = complex(radio * math.cos(angulo), radio * math.sin(angulo))

                registro = evaluar_punto(masa=masa, s=s)
                if registro is not None:
                    hallazgos.append(registro)

    hallazgos.sort(key=lambda item: item["desviacion_vs_base"], reverse=True)
    return hallazgos


def guardar_resultados(resultados: list[dict], carpeta_salida: Path) -> None:
    """Guarda los resultados en JSON y CSV para inspección reproducible."""
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_json = carpeta_salida / "candidatos_modelo.json"
    ruta_csv = carpeta_salida / "candidatos_modelo.csv"

    with ruta_json.open("w", encoding="utf-8") as f_json:
        json.dump(resultados, f_json, indent=2)

    campos = [
        "masa_kg",
        "masa_sobre_m_planck",
        "s_real",
        "s_imag",
        "razon_rs_lc",
        "desviacion_vs_base",
        "z_real",
        "z_imag",
        "dz_ds_real",
        "dz_ds_imag",
    ]
    with ruta_csv.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=campos)
        writer.writeheader()
        writer.writerows(resultados)


def main() -> None:
    ejecutar_pruebas_consistencia()
    resultados = buscar_candidatos()
    carpeta = Path("salida_exploracion")
    guardar_resultados(resultados, carpeta)

    print(f"Pruebas OK | M_PLANCK = {M_PLANCK:.6e} kg | Candidatos: {len(resultados)}")
    print(f"Archivos guardados en: {carpeta.resolve()}")
    for fila in resultados[:10]:
        s_comp = complex(fila["s_real"], fila["s_imag"])
        z_comp = complex(fila["z_real"], fila["z_imag"])
        print(
            f"m={fila['masa_kg']:.3e} kg ({fila['masa_sobre_m_planck']:.2f} M_P) | "
            f"s={s_comp.real:+.4f}{s_comp.imag:+.4f}j | "
            f"r_s/l_c={fila['razon_rs_lc']:.3e} | "
            f"desv={fila['desviacion_vs_base']:.4f} | "
            f"z={z_comp.real:+.4f}{z_comp.imag:+.4f}j"
        )


if __name__ == "__main__":
    main()