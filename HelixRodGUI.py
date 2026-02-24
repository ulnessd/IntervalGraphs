import sys
import numpy as np
import networkx as nx
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QSlider, QGroupBox, QGridLayout)
from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QFont
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


# ==========================================
# 1. THE 1D CONTINUOUS PHYSICS ENGINE
# ==========================================
class HelixMonteCarloEngine:
    def __init__(self, n_rods=40, n_turns=6, length=0.1, J=1.0, xi=1.0):
        self.N = n_rods
        self.T_max = n_turns
        self.L = length
        self.J = J
        self.xi = xi

        # 1D Continuous Position (S goes from 0.0 to T_max)
        # Evenly space them along the entire thread to start
        spacing = self.T_max / self.N
        self.S = np.array([i * spacing for i in range(self.N)])

        self.current_energy = self.calculate_total_energy()

    def check_hard_collision(self, idx, proposed_S):
        """1D continuous collision check with toroidal wrapping."""
        # Distance to all other rods on the continuous wire
        diff = np.abs(self.S - proposed_S)
        # Toroidal wrap distance (e.g., S=5.9 and S=0.1 are 0.2 apart on a 6-turn helix)
        diff = np.minimum(diff, self.T_max - diff)

        # Temporarily remove the rod itself from the check
        diff[idx] = float('inf')

        if np.any(diff < self.L):
            return True  # Collision!
        return False

    def calculate_total_energy(self):
        """Calculates inter-turn attractive energy using angular overlaps."""
        # Convert 1D global position to local angular overlaps
        starts = self.S % 1.0
        ends = starts + self.L

        S1, S2 = np.meshgrid(starts, starts)
        E1, E2 = np.meshgrid(ends, ends)

        # Angular overlap logic
        overlap = np.maximum(0, np.minimum(E1, E2) - np.maximum(S1, S2))
        wrap_1 = np.maximum(0, np.minimum(E1, E2 - 1.0) - np.maximum(S1, S2 - 1.0))
        wrap_2 = np.maximum(0, np.minimum(E1 - 1.0, E2) - np.maximum(S1 - 1.0, S2))
        total_overlap = overlap + wrap_1 + wrap_2

        # Determine turn distance with Toroidal wrapping
        t = np.floor(self.S)
        T1, T2 = np.meshgrid(t, t)
        dt = np.abs(T1 - T2)
        dt = np.minimum(dt, self.T_max - dt)  # Toroidal: Turn 0 and Turn 5 are distance 1

        weights = np.exp(-dt / self.xi)
        weights[dt == 0] = 0.0  # No end-on energy (same turn)

        self.interaction_matrix = total_overlap * weights
        total_E = -self.J * np.sum(np.triu(self.interaction_matrix))
        return total_E

    def step(self, temperature, sweeps=1, step_size=0.1):
        accepted = 0
        attempts = self.N * sweeps

        for _ in range(attempts):
            idx = np.random.randint(self.N)
            old_S = self.S[idx]

            # Propose new 1D position (Toroidal wrap around the whole helix)
            proposed_S = (old_S + np.random.uniform(-step_size, step_size)) % self.T_max

            # 1. Hard Core Repulsion Check
            if self.check_hard_collision(idx, proposed_S):
                continue

            # 2. Thermodynamic Check
            self.S[idx] = proposed_S
            new_energy = self.calculate_total_energy()
            delta_E = new_energy - self.current_energy

            if delta_E <= 0 or (temperature > 0.001 and np.random.rand() < np.exp(-delta_E / temperature)):
                self.current_energy = new_energy
                accepted += 1
            else:
                self.S[idx] = old_S  # Revert

        return accepted / attempts if attempts > 0 else 0


# ==========================================
# 2. VISUALIZATION WIDGETS
# ==========================================
class HelixVisualizer(QWidget):
    """Custom canvas drawing the unrolled continuous helix."""

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.setMinimumHeight(300)
        self.setStyleSheet("background-color: #2b2b2b; border: 1px solid #555;")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        lane_h = h / self.engine.T_max

        # Draw lanes (turns)
        painter.setPen(QPen(QColor(100, 100, 100), 1, Qt.PenStyle.DashLine))
        for t in range(1, self.engine.T_max):
            y = t * lane_h
            painter.drawLine(0, y, w, y)

        painter.setPen(Qt.PenStyle.NoPen)
        colors = [QColor(231, 76, 60), QColor(52, 152, 219), QColor(46, 204, 113),
                  QColor(241, 196, 15), QColor(155, 89, 182), QColor(230, 126, 34)]

        for i in range(self.engine.N):
            S = self.engine.S[i]
            t = int(np.floor(S))
            x_start = S - t

            color = colors[t % len(colors)]
            painter.setBrush(QBrush(color))

            y_top = t * lane_h + (lane_h * 0.1)
            rod_h = lane_h * 0.8

            px_start = x_start * w
            px_width = self.engine.L * w

            # If rod crosses the 1.0 boundary, it draws on THIS turn and the NEXT turn
            if x_start + self.engine.L > 1.0:
                # Draw part on current turn
                w_current = (1.0 - x_start) * w
                painter.drawRect(QRectF(px_start, y_top, w_current, rod_h))

                # Draw remainder on NEXT turn (Toroidally wrapped)
                next_t = (t + 1) % self.engine.T_max
                next_color = colors[next_t % len(colors)]
                painter.setBrush(QBrush(next_color))

                next_y_top = next_t * lane_h + (lane_h * 0.1)
                w_remainder = (self.engine.L - (1.0 - x_start)) * w
                painter.drawRect(QRectF(0, next_y_top, w_remainder, rod_h))
            else:
                painter.drawRect(QRectF(px_start, y_top, px_width, rod_h))


class StripChartCanvas(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = Figure(figsize=(5, 2), dpi=100, facecolor='#f0f0f0')
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.history = []
        self.max_pts = 200
        self.ax.set_title("System Energy (H)", fontsize=10)
        self.ax.set_facecolor('#ffffff')
        self.line, = self.ax.plot([], [], color='#c0392b', linewidth=2)
        self.fig.tight_layout()

    def update_chart(self, new_val):
        self.history.append(new_val)
        if len(self.history) > self.max_pts: self.history.pop(0)
        self.line.set_data(range(len(self.history)), self.history)
        self.ax.set_xlim(0, self.max_pts)
        if len(self.history) > 1:
            ymin, ymax = min(self.history), max(self.history)
            pad = max(0.1, (ymax - ymin) * 0.1)
            self.ax.set_ylim(ymin - pad, ymax + pad)
        self.draw()


class GaugeWidget(QWidget):
    def __init__(self, title):
        super().__init__()
        self.title = title
        self.value = 0.0
        self.setMinimumSize(150, 150)

    def set_value(self, val):
        self.value = val
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        rect = QRectF(10, 20, w - 20, w - 20)

        painter.setPen(QPen(QColor(200, 200, 200), 15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(rect, 210 * 16, -240 * 16)

        span_angle = int(-240 * self.value * 16)
        color = QColor(46, 204, 113) if self.value > 0.1 else QColor(231, 76, 60)
        painter.setPen(QPen(color, 15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(rect, 210 * 16, span_angle)

        painter.setPen(QColor(50, 50, 50))
        painter.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        painter.drawText(QRectF(0, 0, w, 30), Qt.AlignmentFlag.AlignCenter, self.title)
        painter.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        painter.drawText(QRectF(0, h / 2 - 10, w, 40), Qt.AlignmentFlag.AlignCenter, f"{self.value * 100:.1f}%")


class LiveGraphCanvas(FigureCanvasQTAgg):
    """Live-updating NetworkX weighted interval graph."""

    def __init__(self):
        self.fig = Figure(figsize=(3, 3), dpi=100, facecolor='#f0f0f0')
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.ax.set_axis_off()
        self.fig.tight_layout(pad=0)

    def update_graph(self, interaction_matrix, rod_turns):
        self.ax.clear()
        self.ax.set_facecolor('#f0f0f0')

        N = interaction_matrix.shape[0]
        G = nx.Graph()
        G.add_nodes_from(range(N))

        # Add edges for all overlapping rods
        for i in range(N):
            for j in range(i + 1, N):
                w = interaction_matrix[i, j]
                if w > 0.001:  # Only draw meaningful overlaps
                    G.add_edge(i, j, weight=w)

        if G.number_of_nodes() > 0:
            # Keep nodes strictly in a circle so they don't jump around randomly
            pos = nx.circular_layout(G)

            # Match node colors to the physical helix turns
            hex_colors = ['#e74c3c', '#3498db', '#2ecc71', '#f1c40f', '#9b59b6', '#e67e22']
            node_colors = [hex_colors[int(t) % len(hex_colors)] for t in rod_turns]

            # Scale edge thickness by the interaction weight
            edges = G.edges(data=True)
            weights = [d['weight'] * 15 for u, v, d in edges]

            nx.draw_networkx_nodes(G, pos, ax=self.ax, node_color=node_colors,
                                   node_size=60, edgecolors='black', linewidths=0.5)
            if edges:
                nx.draw_networkx_edges(G, pos, ax=self.ax, width=weights,
                                       edge_color='#555555', alpha=0.6)

        self.ax.set_axis_off()
        self.draw()


# ==========================================
# 3. MAIN GUI & CONTROLS
# ==========================================
class HelixApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Continuous Helix with Toroidal Wrapping")
        self.resize(1100, 700)

        self.T_max = 6
        self.engine = HelixMonteCarloEngine(n_rods=30, n_turns=self.T_max, length=0.1, J=1.0, xi=2.0)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # Controls Panel
        controls_panel = QWidget()
        controls_layout = QVBoxLayout(controls_panel)
        controls_panel.setMaximumWidth(320)

        param_group = QGroupBox("System Thermodynamics")
        form = QGridLayout(param_group)

        self.temp_slider, self.temp_label = self.make_slider("Temp (T):", 1, 100, 50, scale=0.01)
        self.N_slider, self.N_label = self.make_slider("Density (N):", 5, 55, 30, scale=1)
        self.len_slider, self.len_label = self.make_slider("Length (L):", 2, 20, 10, scale=0.01)
        self.j_slider, self.j_label = self.make_slider("Coupling (J):", 0, 50, 10, scale=0.1)
        self.xi_slider, self.xi_label = self.make_slider("Decay (\u03BE):", 1, 50, 20, scale=0.1)

        form.addWidget(QLabel("Temp (T):"), 0, 0);
        form.addWidget(self.temp_slider, 0, 1);
        form.addWidget(self.temp_label, 0, 2)
        form.addWidget(QLabel("Rods (N):"), 1, 0);
        form.addWidget(self.N_slider, 1, 1);
        form.addWidget(self.N_label, 1, 2)
        form.addWidget(QLabel("Length (L):"), 2, 0);
        form.addWidget(self.len_slider, 2, 1);
        form.addWidget(self.len_label, 2, 2)
        form.addWidget(QLabel("Coupling (J):"), 3, 0);
        form.addWidget(self.j_slider, 3, 1);
        form.addWidget(self.j_label, 3, 2)
        form.addWidget(QLabel("Decay (\u03BE):"), 4, 0);
        form.addWidget(self.xi_slider, 4, 1);
        form.addWidget(self.xi_label, 4, 2)

        # Connect geometry sliders to auto-reset
        self.N_slider.sliderReleased.connect(self.reset_engine)
        self.len_slider.sliderReleased.connect(self.reset_engine)

        controls_layout.addWidget(param_group)

        self.play_btn = QPushButton("Pause Simulation")
        self.play_btn.setCheckable(True)
        self.play_btn.clicked.connect(self.toggle_sim)
        controls_layout.addWidget(self.play_btn)

        self.reset_btn = QPushButton("Reset Hard Rods")
        self.reset_btn.clicked.connect(self.reset_engine)
        controls_layout.addWidget(self.reset_btn)

        self.gauge = GaugeWidget("Acceptance Rate")
        controls_layout.addWidget(self.gauge, alignment=Qt.AlignmentFlag.AlignHCenter)
        # Add the Live Interval Graph
        self.live_graph = LiveGraphCanvas()
        controls_layout.addWidget(QLabel("<b>Live Interval Graph</b>"), alignment=Qt.AlignmentFlag.AlignHCenter)
        controls_layout.addWidget(self.live_graph)

        # Vis Panel
        vis_panel = QWidget()
        vis_layout = QVBoxLayout(vis_panel)
        self.helix_canvas = HelixVisualizer(self.engine)
        self.strip_chart = StripChartCanvas()

        vis_layout.addWidget(QLabel(
            "<b>1D Continuous Helix Projection</b> (Rods slide seamlessly across turn boundaries. Top and Bottom wrap toroidally)"))
        vis_layout.addWidget(self.helix_canvas, stretch=2)
        vis_layout.addWidget(self.strip_chart, stretch=1)

        layout.addWidget(controls_panel)
        layout.addWidget(vis_panel, stretch=1)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_sim)
        self.timer.start(50)



    def make_slider(self, text, vmin, vmax, vinit, scale):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(vmin, vmax)
        slider.setValue(vinit)
        label = QLabel(f"{vinit * scale:.2f}" if scale < 1 else f"{vinit}")
        label.setMinimumWidth(30)
        # Update label immediately on scroll
        slider.valueChanged.connect(lambda v: label.setText(f"{v * scale:.2f}" if scale < 1 else f"{v}"))
        return slider, label

    def toggle_sim(self):
        if self.play_btn.isChecked():
            self.timer.stop()
            self.play_btn.setText("Resume Simulation")
        else:
            self.timer.start(50)
            self.play_btn.setText("Pause Simulation")

    def reset_engine(self):
        N = self.N_slider.value()
        L = self.len_slider.value() * 0.01

        # Strict hard-core limit: Total length of rods cannot exceed the length of the wire (6.0)
        max_possible_L = (self.T_max / N) * 0.95
        if L > max_possible_L:
            L = max_possible_L
            self.len_slider.setValue(int(L * 100))

        J = self.j_slider.value() * 0.1
        xi = self.xi_slider.value() * 0.1

        self.engine = HelixMonteCarloEngine(n_rods=N, n_turns=self.T_max, length=L, J=J, xi=xi)
        self.helix_canvas.engine = self.engine
        self.strip_chart.history.clear()

        # Force a graph redraw immediately on reset
        self.live_graph.update_graph(self.engine.interaction_matrix, np.floor(self.engine.S))

    def update_sim(self):
        T = self.temp_slider.value() * 0.01
        self.engine.J = self.j_slider.value() * 0.1
        self.engine.xi = self.xi_slider.value() * 0.1

        acc_rate = self.engine.step(temperature=T, sweeps=2)
        self.helix_canvas.update()
        self.strip_chart.update_chart(self.engine.current_energy)
        self.gauge.set_value(acc_rate)

        # Redraw the Live Graph dynamically
        self.live_graph.update_graph(self.engine.interaction_matrix, np.floor(self.engine.S))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HelixApp()
    window.show()
    sys.exit(app.exec())