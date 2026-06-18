#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32
from cv_bridge import CvBridge

import cv2
import numpy as np


VENTANA_CTRL = "AJUSTES"

def _nada(x):
    pass

def crear_trackbars():
    cv2.namedWindow(VENTANA_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA_CTRL, 460, 940)

    # --- AMARILLO ---
    cv2.createTrackbar("A_Hmin", VENTANA_CTRL, 15, 180, _nada)
    cv2.createTrackbar("A_Hmax", VENTANA_CTRL, 45, 180, _nada)
    cv2.createTrackbar("A_Smin", VENTANA_CTRL, 40, 255, _nada)
    cv2.createTrackbar("A_Vmin", VENTANA_CTRL, 196, 255, _nada)

    # --- BLANCO ---
    cv2.createTrackbar("B_Smax", VENTANA_CTRL, 22,  255, _nada)
    cv2.createTrackbar("B_Vmin", VENTANA_CTRL, 191, 255, _nada)
    cv2.createTrackbar("B_AreaMin", VENTANA_CTRL, 300, 3000, _nada)
    cv2.createTrackbar("B_Largo10", VENTANA_CTRL, 20, 80, _nada)

    # --- 4 ESQUINAS DEL IPM ---
    cv2.createTrackbar("TL_x", VENTANA_CTRL, 1,  100, _nada)
    cv2.createTrackbar("TL_y", VENTANA_CTRL, 31, 100, _nada)
    cv2.createTrackbar("TR_x", VENTANA_CTRL, 90, 100, _nada)
    cv2.createTrackbar("TR_y", VENTANA_CTRL, 30, 100, _nada)
    cv2.createTrackbar("BR_x", VENTANA_CTRL, 95, 100, _nada)
    cv2.createTrackbar("BR_y", VENTANA_CTRL, 99, 100, _nada)
    cv2.createTrackbar("BL_x", VENTANA_CTRL, 0,  100, _nada)
    cv2.createTrackbar("BL_y", VENTANA_CTRL, 100, 100, _nada)

    cv2.createTrackbar("Brillo", VENTANA_CTRL, 65, 100, _nada)

    # --- CONTROL DE MOVIMIENTO ---
    cv2.createTrackbar("Vel1000", VENTANA_CTRL, 100, 200, _nada)  # m/s x1000
    cv2.createTrackbar("Kp1000",  VENTANA_CTRL, 3, 3000, _nada)   # ganancia P
    cv2.createTrackbar("Kd1000",  VENTANA_CTRL, 0, 3000, _nada)   # ganancia D
    cv2.createTrackbar("WmaxC",   VENTANA_CTRL, 100, 250, _nada)  # giro max rad/s x100
    # ancho de carril asumido cuando solo se ve una linea (% del ancho BEV)
    cv2.createTrackbar("AnchoC",  VENTANA_CTRL, 50, 100, _nada)
    # espera antes de iniciar la vuelta al perder amarillo (decimas de seg) 10=1.0s
    cv2.createTrackbar("Espera10s", VENTANA_CTRL, 24, 30, _nada)
    # velocidad de giro de la curva a la izquierda (rad/s x100)
    cv2.createTrackbar("WcurvaC", VENTANA_CTRL, 60, 200, _nada)
    # trim: corrige sesgo constante. 100=centro. <100 derecha, >100 izquierda
    cv2.createTrackbar("Trim", VENTANA_CTRL, 100, 200, _nada)


VENTANA_CAM = "AJUSTES CAMARA"

def crear_trackbars_camara():
    cv2.namedWindow(VENTANA_CAM, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA_CAM, 420, 140)
    # tamano (FOV) de la vista de pajaro en pixeles
    cv2.createTrackbar("BEV_ancho", VENTANA_CAM, 420, 800, _nada)
    cv2.createTrackbar("BEV_alto",  VENTANA_CAM, 400, 800, _nada)


def leer_camara():
    bev_w = max(200, cv2.getTrackbarPos("BEV_ancho", VENTANA_CAM))
    bev_h = max(200, cv2.getTrackbarPos("BEV_alto",  VENTANA_CAM))
    return bev_w, bev_h


def leer_trackbars():
    g = lambda n: cv2.getTrackbarPos(n, VENTANA_CTRL)

    amarillo_bajo = np.array([g("A_Hmin"), g("A_Smin"), g("A_Vmin")])
    amarillo_alto = np.array([g("A_Hmax"), 255, 255])
    blanco_bajo   = np.array([0, 0, g("B_Vmin")])
    blanco_alto   = np.array([180, g("B_Smax"), 255])

    b_area  = g("B_AreaMin")
    b_largo = max(10, g("B_Largo10")) / 10.0
    brillo  = max(1, g("Brillo")) / 100.0

    esquinas = {
        "TL": (g("TL_x") / 100.0, g("TL_y") / 100.0),
        "TR": (g("TR_x") / 100.0, g("TR_y") / 100.0),
        "BR": (g("BR_x") / 100.0, g("BR_y") / 100.0),
        "BL": (g("BL_x") / 100.0, g("BL_y") / 100.0),
    }

    vel    = g("Vel1000") / 1000.0
    kp     = g("Kp1000")  / 1000.0
    kd     = g("Kd1000")  / 1000.0
    wmax   = g("WmaxC")   / 100.0
    ancho  = g("AnchoC")  / 100.0
    espera_s = g("Espera10s") / 10.0     # segundos antes de girar
    w_curva  = g("WcurvaC")  / 100.0     # rad/s del giro de curva
    # trim centrado en 100 -> offset de -1.0..+1.0 rad/s (paso fino)
    trim = (g("Trim") - 100) / 100.0

    return (amarillo_bajo, amarillo_alto, blanco_bajo, blanco_alto,
            b_area, b_largo, brillo, esquinas, vel, kp, kd, wmax, ancho,
            espera_s, w_curva, trim)


class DetectorCarril(Node):

    def __init__(self):
        super().__init__('detector_carril')

        self.bridge = CvBridge()
        self.sub = self.create_subscription(
            Image, '/image_raw', self.callback, 10)

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        # ENTREGABLE RC-2: error lateral en metros (para el plot lane_error_s11)
        self.pub_err = self.create_publisher(Float32, '/lane_error', 10)
        # resumen del error por vuelta (promedio): al cerrar cada vuelta
        self.pub_vuelta = self.create_publisher(Float32, '/lane_error_vuelta', 10)
        self.px_per_meter = 600.0   # escala IPM (px por metro)

        self.bev_w = 420
        self.bev_h = 400

        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        self.ultimo_motivo = ""
        self.corriendo = False

        # centroide objetivo suavizado (en x de la BEV)
        self.cx_objetivo = self.bev_w / 2.0

        # controlador PD: error anterior para el termino derivativo
        self.error_prev = 0.0

        # control de curva: momento en que se perdio el amarillo
        self.t_perdio_amarillo = None   # timestamp cuando dejo de ver amarillo
        self.venia_de_curva = False     # True si acaba de salir de una curva

        # ---- CONTEO DE VUELTAS (1 vuelta = 4 giros a la izquierda) ----
        self.en_giro = False
        self.giros = 0
        self.vuelta = 0
        self.GIROS_POR_VUELTA = 4
        self.TOTAL_VUELTAS = 3          # frena y grafica al terminar la 3ra
        self.suma_err = 0.0
        self.n_err = 0
        self.max_err = 0.0
        # resultados de cada vuelta (para el grafico final)
        self.prom_por_vuelta = []      # error promedio de cada vuelta
        self.max_por_vuelta = []       # error maximo de cada vuelta
        # historial de error de la vuelta en curso (para graficar la curva)
        self.err_actual = []
        self.err_por_vuelta = []       # lista de listas (una por vuelta)
        self.grafico_mostrado = False

        crear_trackbars()
        crear_trackbars_camara()
        cv2.namedWindow("CONTROL", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("CONTROL", 320, 140)
        cv2.setMouseCallback("CONTROL", self._click_boton)

        self.get_logger().info("Nodo de seguimiento de carril iniciado")
        self.get_logger().info("Teclas: 's'=START  'x'/espacio=STOP  'q'=salir")

    # -----------------------------------------------------------
    def _click_boton(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < 160:
            self.corriendo = True
            self.cx_objetivo = self.bev_w / 2.0
            self.get_logger().info("START")
        else:
            self.corriendo = False
            self._frenar("STOP manual")

    def _panel_control(self):
        panel = np.zeros((140, 320, 3), dtype=np.uint8)
        col_start = (0, 160, 0) if self.corriendo else (0, 80, 0)
        cv2.rectangle(panel, (10, 20), (150, 120), col_start, -1)
        cv2.putText(panel, "START", (35, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        col_stop = (0, 0, 200) if not self.corriendo else (0, 0, 90)
        cv2.rectangle(panel, (170, 20), (310, 120), col_stop, -1)
        cv2.putText(panel, "STOP", (205, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return panel

    # -----------------------------------------------------------
    def _src_ipm(self, h, w, e):
        return np.float32([
            [e["TL"][0] * w, e["TL"][1] * h],
            [e["TR"][0] * w, e["TR"][1] * h],
            [e["BR"][0] * w, e["BR"][1] * h],
            [e["BL"][0] * w, e["BL"][1] * h],
        ])

    def _warp(self, img, src):
        dst = np.float32([
            [0, 0], [self.bev_w, 0],
            [self.bev_w, self.bev_h], [0, self.bev_h],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(img, M, (self.bev_w, self.bev_h))

    # -----------------------------------------------------------
    def _mascara_color(self, hsv, bajo, alto, area_min, largo_min=None):
        """Mascara limpia. Si largo_min se da, exige forma alargada (lineas)."""
        m = cv2.inRange(hsv, bajo, alto)
        k = np.ones((5, 5), np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k)
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kv)
        return m

    def _linea_principal(self, mask, area_min, largo_min=None):
        """Devuelve (cx, contorno_relleno) de la linea MAS GRANDE/GRUESA.

        Ignora blobs pequenos (ruido). Usa el contorno de mayor area como la
        linea real, asi los colores sueltos no desvian la referencia.
        Devuelve (None, mascara_vacia) si no hay nada valido.
        """
        contornos, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        mejor = None
        mejor_area = area_min
        for c in contornos:
            area = cv2.contourArea(c)
            if area < mejor_area:
                continue
            if largo_min is not None:
                (_, _), (rw, rh), _ = cv2.minAreaRect(c)
                largo = max(rw, rh)
                corto = max(min(rw, rh), 1.0)
                if largo / corto < largo_min:
                    continue
            mejor_area = area
            mejor = c

        solo = np.zeros_like(mask)
        if mejor is None:
            return None, solo

        cv2.drawContours(solo, [mejor], -1, 255, thickness=cv2.FILLED)
        M = cv2.moments(mejor)
        cx = M['m10'] / M['m00'] if M['m00'] > 0 else None
        return cx, solo

    # -----------------------------------------------------------
    def _frenar(self, motivo):
        self.pub_cmd.publish(Twist())
        if motivo != self.ultimo_motivo:
            self.get_logger().warn(f"STOP: {motivo}")
            self.ultimo_motivo = motivo

    def _avanzar(self, vel, w):
        t = Twist()
        t.linear.x = float(vel)
        t.angular.z = float(w)
        self.pub_cmd.publish(t)
        self.ultimo_motivo = ""

    # -----------------------------------------------------------
    def _mostrar_grafico(self):
        """Al terminar las 3 vueltas: grafico por vuelta + total. Guarda PNG."""
        if self.grafico_mostrado:
            return
        self.grafico_mostrado = True
        try:
            import matplotlib
            matplotlib.use('Agg')   # backend sin ventana: siempre funciona
            import matplotlib.pyplot as plt
        except Exception as e:
            self.get_logger().warn(f"No se pudo cargar matplotlib: {e}")
            return

        proms = self.prom_por_vuelta
        maxs = self.max_por_vuelta
        n = len(proms)
        if n == 0:
            self.get_logger().warn("No hay datos de vueltas para graficar.")
            return
        total = sum(proms)                       # suma de los 3 promedios
        prom_global = (total / n) if n else 0.0

        fig, axs = plt.subplots(2, 2, figsize=(11, 7))
        fig.suptitle("CapyTown RC-2 - Error lateral por vuelta", fontsize=14)

        # --- graficos: la curva de error de cada vuelta ---
        for idx in range(4):
            ax = axs[idx // 2][idx % 2]
            if idx < 3 and idx < len(self.err_por_vuelta) and self.err_por_vuelta[idx]:
                datos = self.err_por_vuelta[idx]
                ax.plot(datos, color='tab:blue')
                ax.axhline(0, ls='--', c='gray')
                ax.axhline(0.03, ls=':', c='red', alpha=0.5)
                ax.axhline(-0.03, ls=':', c='red', alpha=0.5)
                ax.set_title(f"Vuelta {idx+1}  (prom {proms[idx]:.3f} m, max {maxs[idx]:.3f} m)")
                ax.set_xlabel("muestras"); ax.set_ylabel("error (m)")
                ax.grid(True, alpha=0.3)
            elif idx == 3:
                # 4to grafico: barras con resumen + total
                etiquetas = [f"V{i+1}" for i in range(n)] + ["TOTAL"]
                valores = list(proms) + [total]
                colores = ['tab:blue'] * n + ['tab:green']
                ax.bar(etiquetas, valores, color=colores)
                for x, v in enumerate(valores):
                    ax.text(x, v, f"{v:.3f}", ha='center', va='bottom', fontsize=9)
                ax.set_title(f"Promedio por vuelta + TOTAL (global {prom_global:.3f} m)")
                ax.set_ylabel("error (m)")
                ax.grid(True, axis='y', alpha=0.3)
            else:
                ax.axis('off')

        plt.tight_layout()
        ruta = "/root/lane_error_s11.png"
        try:
            plt.savefig(ruta, dpi=130)
            self.get_logger().info(f"GRAFICO GUARDADO en: {ruta}")
        except Exception as e:
            # fallback: guardar en el directorio actual
            plt.savefig("lane_error_s11.png", dpi=130)
            self.get_logger().info("GRAFICO GUARDADO en: lane_error_s11.png")
        self.get_logger().info(
            f"TOTAL (suma de promedios): {total:.3f} m | "
            f"promedio global: {prom_global:.3f} m")

    # -----------------------------------------------------------
    def callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w, _ = frame.shape

        (amarillo_bajo, amarillo_alto, blanco_bajo, blanco_alto,
         b_area, b_largo, brillo, esquinas, vel, kp, kd, wmax, ancho,
         espera_s, w_curva, trim) = leer_trackbars()

        # tamano (FOV) de la vista de pajaro, ajustable en AJUSTES CAMARA
        self.bev_w, self.bev_h = leer_camara()

        # contraste
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        realzado = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        # ====== VISTA HUMANO ======
        src = self._src_ipm(h, w, esquinas)
        oscuro = cv2.convertScaleAbs(frame, alpha=brillo, beta=0)
        vista_humano = oscuro.copy()
        cv2.polylines(vista_humano, [src.astype(np.int32)], True, (0, 0, 255), 2)

        # ====== VISTA DE PAJARO ======
        bev_color = self._warp(realzado, src)
        hsv = cv2.cvtColor(bev_color, cv2.COLOR_BGR2HSV)

        # mascaras crudas
        ma_raw = self._mascara_color(hsv, amarillo_bajo, amarillo_alto, b_area)
        mb_raw = self._mascara_color(hsv, blanco_bajo, blanco_alto, b_area)

        # ---- LINEA PRINCIPAL (la mas grande/gruesa) de cada color ----
        cx_amarillo, ma = self._linea_principal(ma_raw, b_area)
        cx_blanco,   mb = self._linea_principal(mb_raw, b_area, b_largo)

        cx_img = self.bev_w // 2
        bev_robot = np.zeros_like(bev_color)
        bev_robot[ma > 0] = (0, 255, 255)
        bev_robot[mb > 0] = (255, 255, 255)
        cv2.line(bev_robot, (cx_img, 0), (cx_img, self.bev_h), (120, 120, 120), 1)

        # =====================================================
        # SEGUIMIENTO: recto+correccion si ve amarillo; curva si no
        # =====================================================
        ve_amarillo = cx_amarillo is not None
        ve_blanco   = cx_blanco is not None
        carril_completo = (ve_amarillo and ve_blanco and cx_blanco > cx_amarillo)

        # objetivo del carril (solo cuando hay amarillo)
        ancho_def = self.bev_w * ancho
        if carril_completo:
            cx_carril = (cx_amarillo + cx_blanco) / 2.0
        elif ve_amarillo:
            cx_carril = cx_amarillo + ancho_def / 2.0
        else:
            cx_carril = None

        # marca de tiempo: cuando se perdio el amarillo
        ahora = self.get_clock().now().nanoseconds * 1e-9
        if ve_amarillo:
            self.t_perdio_amarillo = None
        elif self.t_perdio_amarillo is None:
            self.t_perdio_amarillo = ahora

        estado = ""

        if not self.corriendo:
            self._frenar("detenido (pulsa START)")
            estado = "DETENIDO"

        elif ve_amarillo and not (self.venia_de_curva and not carril_completo):
            # ---- VE EL AMARILLO: sigue su carril (recto + correccion) ----
            self.en_giro = False   # ya no esta girando: listo para el proximo giro
            # si venimos de una curva y ya reaparecio el carril COMPLETO,
            # saltar directo al centro para centrarse de inmediato (no tarde)
            if self.venia_de_curva and carril_completo:
                self.cx_objetivo = cx_carril       # salto directo
                self.venia_de_curva = False
            else:
                self.cx_objetivo = 0.6 * self.cx_objetivo + 0.4 * cx_carril

            error = self.cx_objetivo - cx_img

            if vel <= 0.0:
                self._frenar("velocidad en 0 (sube Vel1000)")
                estado = f"LISTO err:{error:+.0f}px"
                self.error_prev = error
            else:
                # ---- CONTROLADOR PD + TRIM ----
                derivada = error - self.error_prev      # cambio del error por ciclo
                w_giro = -(kp * error + kd * derivada) + trim
                w_giro = float(np.clip(w_giro, -wmax, wmax))
                self._avanzar(vel, w_giro)
                self.error_prev = error
                estado = f"CARRIL e:{error:+.0f} d:{derivada:+.0f} w:{w_giro:+.2f}"

        else:
            # ---- EN CURVA: girar a la izquierda hasta ver el CARRIL COMPLETO ----
            # (si venimos de curva y solo hay amarillo, seguimos girando; asi no
            #  corta antes de tiempo y no se queda siguiendo el amarillo torcido)
            t_espera = (ahora - self.t_perdio_amarillo) if self.t_perdio_amarillo else 0.0

            if vel <= 0.0:
                self._frenar("velocidad en 0 (sube Vel1000)")
                estado = "LISTO (curva)"
            elif (not ve_amarillo) and t_espera < espera_s:
                # espera antes de iniciar la curva: avanza RECTO
                self._avanzar(vel, 0.0)
                estado = f"ESPERA {t_espera:0.1f}/{espera_s:0.1f}s"
            else:
                # vuelta suave a la izquierda mientras avanza,
                # SE CORTA SOLA cuando aparezca amarillo+blanco (carril_completo)
                w_aplicado = abs(w_curva)

                # ---- NO PISAR EL AMARILLO ----
                # si durante el giro todavia se ve el amarillo y esta muy a la
                # izquierda (cerca del borde), reducir el giro para no cerrarse
                # encima de el. margen = % del ancho desde el borde izquierdo.
                if ve_amarillo:
                    borde_seguro = self.bev_w * 0.22   # zona de proteccion izq
                    if cx_amarillo < borde_seguro:
                        # cuanto mas pegado al borde, menos gira (hasta 0)
                        factor = max(0.0, cx_amarillo / borde_seguro)
                        w_aplicado = abs(w_curva) * factor

                self._avanzar(vel, w_aplicado)
                self.venia_de_curva = True
                # ---- contar 1 giro al INICIAR cada curva (no cada frame) ----
                if not self.en_giro:
                    self.en_giro = True
                    self.giros += 1
                    if self.giros >= self.GIROS_POR_VUELTA:
                        self.vuelta += 1
                        prom = (self.suma_err / self.n_err) if self.n_err else 0.0
                        self.get_logger().info(
                            f"VUELTA {self.vuelta} completada | "
                            f"error promedio: {prom:.3f} m | "
                            f"error maximo: {self.max_err:.3f} m")
                        mv = Float32(); mv.data = float(prom)
                        self.pub_vuelta.publish(mv)
                        # guardar resultados de esta vuelta
                        self.prom_por_vuelta.append(prom)
                        self.max_por_vuelta.append(self.max_err)
                        self.err_por_vuelta.append(list(self.err_actual))
                        # reiniciar acumuladores para la siguiente vuelta
                        self.giros = 0
                        self.suma_err = 0.0
                        self.n_err = 0
                        self.max_err = 0.0
                        self.err_actual = []
                        # ¿completamos las 3 vueltas? -> frenar y graficar
                        if self.vuelta >= self.TOTAL_VUELTAS:
                            self.corriendo = False
                            self._frenar("3 vueltas completadas")
                            self._mostrar_grafico()
                estado = f"CURVA IZQ w:{w_aplicado:0.2f} | giro {self.giros}/4 v{self.vuelta+1}"
            self.cx_objetivo = float(cx_img)
            self.error_prev = 0.0   # reset: evita salto del termino D al volver

        # ---- dibujos ----
        yc = int(self.bev_h * 0.78)
        if cx_amarillo is not None:
            cv2.circle(bev_robot, (int(cx_amarillo), yc), 6, (0, 255, 255), -1)
        if cx_blanco is not None:
            cv2.circle(bev_robot, (int(cx_blanco), yc), 6, (255, 255, 255), -1)
        # centroide objetivo (punto rojo) - SIEMPRE visible
        cv2.circle(bev_robot, (int(self.cx_objetivo), yc), 8, (0, 0, 255), -1)

        color_estado = (0, 200, 0) if self.corriendo else (0, 0, 255)
        cv2.rectangle(bev_robot, (0, 0), (self.bev_w, 30), (0, 0, 0), -1)
        cv2.putText(bev_robot, estado, (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_estado, 2)

        # ENTREGABLE RC-2: publicar /lane_error en metros (NO afecta el movimiento)
        if cx_carril is not None:
            error_px = cx_carril - cx_img
        else:
            error_px = self.cx_objetivo - cx_img
        error_m = float(error_px) / self.px_per_meter
        msg_err = Float32()
        msg_err.data = error_m
        self.pub_err.publish(msg_err)

        # acumular error de la vuelta actual (solo si esta corriendo)
        if self.corriendo:
            self.suma_err += abs(error_m)
            self.n_err += 1
            if abs(error_m) > self.max_err:
                self.max_err = abs(error_m)
            self.err_actual.append(error_m)   # historial para el grafico

        cv2.putText(bev_robot, f"lane_error: {error_m:+.3f} m",
                    (8, self.bev_h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1)

        cv2.imshow("CONTROL",      self._panel_control())
        cv2.imshow("VISTA HUMANO", vista_humano)
        cv2.imshow("BEV ROBOT",    bev_robot)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('s'):
            self.corriendo = True
            self.cx_objetivo = self.bev_w / 2.0
            self.get_logger().info("START")
        elif tecla == ord('x') or tecla == ord(' '):
            self.corriendo = False
            self._frenar("STOP manual")
        elif tecla == ord('q'):
            self._frenar("salida")
            raise KeyboardInterrupt


def main():
    rclpy.init()
    node = DetectorCarril()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()