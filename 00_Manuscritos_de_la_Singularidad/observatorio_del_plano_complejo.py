import math
import random
import sys
import pygame

# --- CONSTANTES FÍSICAS FUNDAMENTALES (SI) ---
HBAR = 1.054571817e-34  # J*s
C = 2.99792458e8        # m/s
G = 6.67430e-11         # m^3 / (kg * s^2)
M_PLANCK = math.sqrt(HBAR * C / G)

# --- CONFIGURACIÓN DE PANTALLA ---
WIDTH, HEIGHT = 1280, 800
CENTER_X, CENTER_Y = WIDTH // 2, HEIGHT // 2
FPS = 60

# Paleta de colores Sci-Fi / Neón
BG_COLOR = (6, 8, 18)
GRID_COLOR = (20, 28, 52)
CYAN_GLOW = (0, 240, 255)
MAGENTA_GLOW = (255, 40, 140)
GOLD_GLOW = (255, 200, 60)
PURPLE_CORE = (110, 30, 220)
TEXT_MAIN = (225, 235, 250)
TEXT_DIM = (120, 140, 175)


def calcular_z_y_derivada(
    masa: float,
    s: complex,
    psi_0: complex = 120.0 + 30.0j,
    tau: complex = 1.5 + 0.0j,
    incluir_acoplamiento_qg: bool = True,
) -> tuple[complex, complex, float]:
    """Calcula Z(s), su derivada analítica dZ/ds y la razón adimensional r_s / lambda_c."""
    razon_qg = 2.0 * ((masa / M_PLANCK) ** 2) if incluir_acoplamiento_qg else 0.0
    num = 3.0 * (psi_0 + 900.0)
    interno = 1.0 + 4096.0 * (s * s) + (1j * razon_qg)
    denominador = tau * interno

    if abs(denominador) < 1e-18:
        denominador = complex(1e-18, 1e-18)

    z_val = num / denominador
    d_prima = tau * (8192.0 * s)
    dz_ds = -num * d_prima / (denominador * denominador)
    return z_val, dz_ds, razon_qg


class ParticulaSonda:
    """Representa un candidato s en órbita dentro del plano complejo."""

    def __init__(self, radio_s: float, angulo: float, velocidad: float):
        self.radio_s = radio_s
        self.angulo = angulo
        self.velocidad = velocidad
        self.historial: list[tuple[float, float]] = []
        self.max_historial = 28

    def actualizar(self, dt: float, masa: float, acoplamiento: bool):
        self.angulo += self.velocidad * dt
        s = complex(
            self.radio_s * math.cos(self.angulo),
            self.radio_s * math.sin(self.angulo),
        )
        z_val, _, _ = calcular_z_y_derivada(masa, s, incluir_acoplamiento_qg=acoplamiento)

        # Escala visual en pantalla
        escala_s = 650.0
        px = CENTER_X + s.real * escala_s
        py = CENTER_Y - s.imag * escala_s

        # Perturbación visual inducida por la fase y magnitud de Z
        mag_log = min(math.log10(abs(z_val) + 1.0) * 8.0, 45.0)
        fase = math.atan2(z_val.imag, z_val.real)
        px += math.cos(fase) * mag_log * 0.35
        py -= math.sin(fase) * mag_log * 0.35

        self.historial.append((px, py))
        if len(self.historial) > self.max_historial:
            self.historial.pop(0)

        return s, z_val


def dibujar_glow(surface: pygame.Surface, color: tuple, pos: tuple[int, int], radio: int, capas: int = 5):
    """Dibuja un resplandor suave multicapa."""
    for i in range(capas, 0, -1):
        r = int(radio * (1 + i * 0.45))
        alpha = int(45 / i)
        glow_surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (*color, alpha), (r, r), r)
        surface.blit(glow_surf, (pos[0] - r, pos[1] - r), special_flags=pygame.BLEND_RGBA_ADD)


def dibujar_cuadricula(surface: pygame.Surface, escala: float):
    """Dibuja el plano complejo s con ejes y círculos de radio constante."""
    # Círculos de radio s (0.05, 0.15, 0.25, 0.40) como en el modelo original
    for r_s in (0.05, 0.15, 0.25, 0.40, 0.55):
        radio_px = int(r_s * escala)
        pygame.draw.circle(surface, GRID_COLOR, (CENTER_X, CENTER_Y), radio_px, 1)

    # Ejes Real e Imaginario
    pygame.draw.line(surface, (35, 50, 85), (0, CENTER_Y), (WIDTH, CENTER_Y), 1)
    pygame.draw.line(surface, (35, 50, 85), (CENTER_X, 0), (CENTER_X, HEIGHT), 1)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Explorador Cuántico-Gravitatorio | Modelo Z(s)")
    clock = pygame.time.Clock()

    font_title = pygame.font.SysFont("consolas", 22, bold=True)
    font_ui = pygame.font.SysFont("consolas", 15)
    font_small = pygame.font.SysFont("consolas", 13)

    # Estrellas de fondo
    estrellas = [
        (random.randint(0, WIDTH), random.randint(0, HEIGHT), random.uniform(0.5, 2.0))
        for _ in range(140)
    ]

    # Crear sondas en los radios del script original
    sondas: list[ParticulaSonda] = []
    for r in (0.05, 0.15, 0.25, 0.40):
        num_sondas = int(12 + r * 40)
        for i in range(num_sondas):
            ang = (2.0 * math.pi * i) / num_sondas
            vel = (0.35 / (r + 0.1)) * (1 if i % 2 == 0 else -0.7)
            sondas.append(ParticulaSonda(r, ang, vel))

    # Estado inicial (cercano a la masa de Planck para ver efectos intensos)
    log_masa = math.log10(M_PLANCK)
    acoplamiento_qg = True
    pausado = False
    tiempo = 0.0
    escala_s = 650.0

    while True:
        dt = clock.tick(FPS) / 1000.0
        if not pausado:
            tiempo += dt

        # --- EVENTOS Y CONTROLES ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_SPACE:
                    acoplamiento_qg = not acoplamiento_qg
                elif event.key == pygame.K_p:
                    pausado = not pausado
                elif event.key == pygame.K_r:
                    log_masa = math.log10(M_PLANCK)

        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            log_masa = min(log_masa + 1.2 * dt, -5.0)
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            log_masa = max(log_masa - 1.2 * dt, -12.0)

        masa_actual = 10.0 ** log_masa
        razon_m_planck = masa_actual / M_PLANCK

        # --- RENDERIZADO ---
        screen.fill(BG_COLOR)

        # Fondo estelar con parpadeo sutil
        for idx, (sx, sy, brillo) in enumerate(estrellas):
            c_val = int(70 + 45 * math.sin(tiempo * 2.0 + idx))
            pygame.draw.circle(screen, (c_val, c_val + 15, c_val + 35), (sx, sy), int(brillo))

        dibujar_cuadricula(screen, escala_s)

        # --- SINGULARIDAD CENTRAL (Horizonte de Eventos Cuántico) ---
        # Radio visual escala con la razón masa / M_Planck
        radio_nucleo = int(max(12, min(95, 22 + 18 * math.log10(razon_m_planck + 0.1))))
        pulso = int(4 * math.sin(tiempo * 5.0))
        color_nucleo = MAGENTA_GLOW if acoplamiento_qg else CYAN_GLOW

        dibujar_glow(screen, color_nucleo, (CENTER_X, CENTER_Y), radio_nucleo + pulso, capas=6)
        pygame.draw.circle(screen, (10, 5, 20), (CENTER_X, CENTER_Y), radio_nucleo)
        pygame.draw.circle(screen, color_nucleo, (CENTER_X, CENTER_Y), radio_nucleo, 2)

        # Polos de resonancia donde 1 + 4096*s^2 + i*razon_qg = 0
        razon_qg = 2.0 * (razon_m_planck ** 2) if acoplamiento_qg else 0.0
        s_polo = (-1.0 - 1j * razon_qg) / 4096.0
        raiz_polo = s_polo ** 0.5
        for signo in (1, -1):
            px_polo = int(CENTER_X + signo * raiz_polo.real * escala_s)
            py_polo = int(CENTER_Y - signo * raiz_polo.imag * escala_s)
            if 0 <= px_polo <= WIDTH and 0 <= py_polo <= HEIGHT:
                dibujar_glow(screen, GOLD_GLOW, (px_polo, py_polo), 10, capas=4)
                pygame.draw.circle(screen, GOLD_GLOW, (px_polo, py_polo), 4)

        # --- ACTUALIZAR Y DIBUJAR SONDAS CANDIDATAS ---
        max_desviacion = 0.0
        for sonda in sondas:
            if not pausado:
                s_val, z_qg = sonda.actualizar(dt, masa_actual, acoplamiento_qg)
            else:
                s_val = complex(
                    sonda.radio_s * math.cos(sonda.angulo),
                    sonda.radio_s * math.sin(sonda.angulo),
                )
                z_qg, _, _ = calcular_z_y_derivada(masa_actual, s_val, incluir_acoplamiento_qg=acoplamiento_qg)

            z_base, _, _ = calcular_z_y_derivada(masa_actual, s_val, incluir_acoplamiento_qg=False)
            desv = abs(z_qg - z_base) / max(abs(z_base), 1e-18)
            if desv > max_desviacion:
                max_desviacion = desv

            # Color interpolado según la desviación respecto al modelo base
            factor = min(desv / 0.5, 1.0)
            color_sonda = (
                int(CYAN_GLOW[0] * (1 - factor) + GOLD_GLOW[0] * factor),
                int(CYAN_GLOW[1] * (1 - factor) + GOLD_GLOW[1] * factor),
                int(CYAN_GLOW[2] * (1 - factor) + GOLD_GLOW[2] * factor),
            )

            # Estela
            if len(sonda.historial) > 2:
                pygame.draw.lines(screen, color_sonda, False, sonda.historial, 1)

            if sonda.historial:
                hx, hy = int(sonda.historial[-1][0]), int(sonda.historial[-1][1])
                pygame.draw.circle(screen, color_sonda, (hx, hy), 3)

        # --- SONDA INTERACTIVA DEL RATÓN ---
        mx, my = pygame.mouse.get_pos()
        s_mouse = complex((mx - CENTER_X) / escala_s, -(my - CENTER_Y) / escala_s)
        z_m, dz_m, r_qg_m = calcular_z_y_derivada(masa_actual, s_mouse, incluir_acoplamiento_qg=acoplamiento_qg)
        z_m_base, _, _ = calcular_z_y_derivada(masa_actual, s_mouse, incluir_acoplamiento_qg=False)
        desv_mouse = abs(z_m - z_m_base) / max(abs(z_m_base), 1e-18)

        # Vector de derivada compleja dZ/ds en el cursor
        ang_dz = math.atan2(dz_m.imag, dz_m.real)
        len_dz = min(max(math.log10(abs(dz_m) + 1.0) * 14.0, 15.0), 90.0)
        end_x = mx + math.cos(ang_dz) * len_dz
        end_y = my - math.sin(ang_dz) * len_dz

        pygame.draw.line(screen, (80, 120, 180), (CENTER_X, CENTER_Y), (mx, my), 1)
        pygame.draw.line(screen, GOLD_GLOW, (mx, my), (int(end_x), int(end_y)), 2)
        dibujar_glow(screen, CYAN_GLOW, (mx, my), 8, capas=3)
        pygame.draw.circle(screen, (255, 255, 255), (mx, my), 4)

        # --- HUD / TELEMETRÍA ---
        panel = pygame.Surface((430, 265), pygame.SRCALPHA)
        panel.fill((10, 16, 34, 200))
        pygame.draw.rect(panel, (45, 75, 130, 180), panel.get_rect(), 1)
        screen.blit(panel, (20, 20))

        estado_qg = "ACTIVO (i * r_s/λ_c)" if acoplamiento_qg else "DESACTIVADO (Base)"
        color_estado = MAGENTA_GLOW if acoplamiento_qg else CYAN_GLOW

        lineas_hud = [
            ("TELEMETRÍA CUÁNTICO-GRAVITATORIA", font_title, CYAN_GLOW),
            (f"Masa (m):        {masa_actual:.3e} kg", font_ui, TEXT_MAIN),
            (f"Razón m / M_P:   {razon_m_planck:.4f} M_Planck", font_ui, GOLD_GLOW),
            (f"Acoplamiento QG: {estado_qg}", font_ui, color_estado),
            (f"Cociente r_s/λ_c:{r_qg_m:.4e}", font_ui, TEXT_MAIN),
            (f"Cursor s:        {s_mouse.real:+.3f} {s_mouse.imag:+.3f}j", font_ui, TEXT_MAIN),
            (f"|Z(s)|:          {abs(z_m):.4e}", font_ui, TEXT_MAIN),
            (f"|dZ/ds|:         {abs(dz_m):.4e}", font_ui, TEXT_MAIN),
            (f"Desv. vs Base:   {desv_mouse * 100:.2f}% (Máx enjambre: {max_desviacion * 100:.1f}%)", font_ui, GOLD_GLOW),
        ]

        y_offset = 32
        for texto, fuente, col in lineas_hud:
            surf_txt = fuente.render(texto, True, col)
            screen.blit(surf_txt, (34, y_offset))
            y_offset += 26

        # Leyenda de controles inferior
        controles = "[W/S o Flechas] Ajustar Masa  |  [ESPACIO] Alternar Acoplamiento QG  |  [R] Reset Masa Planck  |  [P] Pausa"
        surf_ctrl = font_small.render(controles, True, TEXT_DIM)
        screen.blit(surf_ctrl, (20, HEIGHT - 30))

        pygame.display.flip()


if __name__ == "__main__":
    main()