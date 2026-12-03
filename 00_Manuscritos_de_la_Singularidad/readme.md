Nota aclaratoria: Alcance físico y matemático del proyectoLo que es real y físicamente válido:Constantes y escalas fundamentales: Los valores de $\hbar$, $c$, $G$, la Masa de Planck ($M_{\text{Planck}}$), el radio de Schwarzschild ($r_s$) y la longitud de Compton reducida ($\lambda_c$) son definiciones y constantes estándar de la física.Rigor matemático y computacional: El cálculo complejo de $Z(M,s)$, su derivada analítica $dZ/ds$, la verificación frente a la derivada numérica, la simetría $s \to -s$ y los datos exportados son exactos dentro de la ecuación programada.   Lo que no es evidencia física real:La ecuación $Z(M,s)$ y sus parámetros: La función racional y sus coeficientes (4096, 900, $\Psi_0 = 120 + 30i$, $\tau = 1.5$) forman un modelo fenomenológico construido a mano, no una ley física derivada de principios fundamentales ni comprobada experimentalmente.   Los candidatos y la visualización: Los puntos de máxima desviación y la animación en Pygame reflejan el comportamiento interno de esa fórmula matemática en un barrido numérico, no mediciones reales ni demostraciones de gravedad cuántica.
```markdown
# Exploración Computacional de Candidatos en un Modelo Efectivo

**Autor:** Nadal Ferrá, Investigador Independiente  
**Fecha:** 03/12/2026

## ¿Qué hace este proyecto?

Este proyecto explora mediante programación cómo responde un modelo matemático de prueba cuando se combinan escalas físicas muy pequeñas (cuánticas) con escalas gravitatorias dentro de un espacio de parámetros.

El código recorre de forma automática distintos valores de masa y parámetros complejos, filtra los resultados que se mantienen estables y detecta en qué regiones el acoplamiento entre escalas produce un cambio relevante respecto al comportamiento base.

## ¿Cómo funciona?

1. **Definición de escalas:** Compara la escala gravitatoria y la escala cuántica asociada a cada masa analizada.
2. **Barrido de parámetros:** Evalúa de manera sistemática miles de combinaciones entre rangos de masa y estados complejos.
3. **Filtrado y selección:** Descarta valores inestables o triviales y conserva únicamente los puntos donde la variación supera un umbral significativo.
4. **Análisis de resultados:** Identifica las zonas donde el cruce de escalas modifica de forma apreciable la respuesta del modelo.

## Alcance y limitaciones

* **Es un modelo matemático efectivo:** Sirve para analizar coherencia numérica, estabilidad y comportamiento paramétrico.
* **No es una ley física demostrada:** Los resultados muestran propiedades internas del modelo computacional y requieren derivación teórica fundamental y contraste experimental para tener validez física real.

```
