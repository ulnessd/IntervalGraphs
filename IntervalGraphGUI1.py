import sys
import numpy as np
import random
import networkx as nx
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Signal

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QTabWidget, QPushButton, QLabel,
                               QComboBox, QSlider, QGroupBox, QFormLayout, QFrame)
from PySide6.QtCore import Qt

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
import concurrent.futures
import math


def simulate_batch(args):
    """
    Runs a batch of graph simulations purely in math/numpy.
    Must be a top-level function for multiprocessing to work.
    """
    batch_size, n, dist_type, mean_length, is_periodic = args

    # Store results for this batch: 9 lists for the 9 metrics
    batch_results = {i: [] for i in range(9)}

    for _ in range(batch_size):
        # 1. Generate Geometry
        starts = np.random.uniform(0, 1, n)
        if dist_type == "Exponential":
            lengths = np.random.exponential(scale=mean_length, size=n)
        else:
            shape_k = 2.0
            lengths = np.random.gamma(shape=shape_k, scale=mean_length / shape_k, size=n)

        ends = starts + lengths
        if not is_periodic:
            ends = np.clip(ends, 0, 1.0)

        # 2. Build Adjacency Matrix (Vectorized for extreme speed)
        # S1, S2 are n x n matrices of starts. E1, E2 are ends.
        S1, S2 = np.meshgrid(starts, starts)
        E1, E2 = np.meshgrid(ends, ends)

        adj = (np.maximum(S1, S2) <= np.minimum(E1, E2))

        # Periodic overlap logic (simplified gap check)
        if is_periodic:
            wrap_adj_1 = (np.maximum(S1, S2 - 1.0) <= np.minimum(E1, E2 - 1.0))
            wrap_adj_2 = (np.maximum(S1 - 1.0, S2) <= np.minimum(E1 - 1.0, E2))
            adj = adj | wrap_adj_1 | wrap_adj_2

        np.fill_diagonal(adj, False)  # No self-loops

        # --- TOPOLOGICAL METRICS (Using Scipy) ---
        sparse_adj = csr_matrix(adj)
        n_components, labels = connected_components(sparse_adj, directed=False)

        # 0. Connected Components
        batch_results[0].append(n_components)

        # 1. Average Degree (Degree Distribution proxy for the whole graph)
        degrees = np.sum(adj, axis=1)
        batch_results[1].append(np.mean(degrees))

        # 2. Giant Component Size
        if n > 0:
            giant_comp = np.max(np.bincount(labels))
            batch_results[2].append(giant_comp)

        # 5. Graph Density
        density = np.sum(adj) / (n * (n - 1)) if n > 1 else 0
        batch_results[5].append(density)

        # 8. Component Diameter (Longest shortest-path in the graph)
        # Warning: Shortest path can be heavy, but csgraph is optimized in C.
        dist_matrix = shortest_path(sparse_adj, directed=False, unweighted=True)
        # Filter out infinities (disconnected nodes)
        finite_dists = dist_matrix[np.isfinite(dist_matrix)]
        diameter = np.max(finite_dists) if len(finite_dists) > 0 else 0
        batch_results[8].append(diameter)

        # --- GEOMETRIC METRICS (Using Sweep-line) ---
        # For simplicity in the prototype, we calculate sweep metrics on the linear projection
        events = []
        for s, e in zip(starts, ends):
            events.append((s, 1))  # +1 for interval start
            events.append((e, -1))  # -1 for interval end
        events.sort(key=lambda x: x[0])

        current_overlap = 0
        max_clique = 0
        covered_length = 0
        last_x = 0

        for x, event_type in events:
            if current_overlap > 0:
                covered_length += (x - last_x)

            current_overlap += event_type
            if current_overlap > max_clique:
                max_clique = current_overlap
            last_x = x

        # 3. Max Clique Size
        batch_results[3].append(max_clique)

        # 7. Domain Coverage (Cap at 1.0 for conventional)
        batch_results[7].append(min(1.0, covered_length) if not is_periodic else covered_length)

        # 4. Independence Number (Greedy interval scheduling)
        # Sort intervals by end time
        sorted_intervals = sorted(zip(starts, ends), key=lambda item: item[1])
        indep_num = 0
        last_end = -float('inf')
        for s, e in sorted_intervals:
            if s >= last_end:
                indep_num += 1
                last_end = e
        batch_results[4].append(indep_num)

        # 6. Clustering Coefficient (Approximation using trace of A^3)
        # A^3 diagonal is 2 * triangles.
        if n > 2:
            A3 = np.linalg.matrix_power(adj.astype(int), 3)
            triangles = np.trace(A3) / 6
            possible_triangles = np.sum([d * (d - 1) / 2 for d in degrees])
            cc = triangles / possible_triangles if possible_triangles > 0 else 0
            batch_results[6].append(cc)
        else:
            batch_results[6].append(0)

    return batch_results

class PlaceholderCanvas(QFrame):
    """A simple placeholder frame to represent where drawing/plotting will happen."""

    def __init__(self, title):
        super().__init__()
        self.setFrameStyle(QFrame.Shape.Box | QFrame.Shadow.Sunken)
        self.setLineWidth(2)
        layout = QVBoxLayout()
        label = QLabel(title)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        self.setLayout(layout)
        self.setStyleSheet("background-color: #f0f0f0; color: #555;")


from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QPainter, QPen, QColor
from PySide6.QtCore import Qt, QPointF


class IntervalDrawingCanvas(QWidget):
    intervals_updated = Signal(list)  # Add this line!

    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_periodic = False
        self.intervals = []  # Store tuples of (start_x, end_x, y_position)
        self.current_interval = None  # (start_x, current_x, y_position)
        self.next_y_pos = 30  # Stacking height for visual clarity
        self.y_spacing = 30

        # Appearance
        self.setStyleSheet("background-color: white; border: 1px solid #ccc;")
        self.setMinimumSize(400, 300)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # Start a new interval
            self.current_interval = [event.position().x(), event.position().x(), self.next_y_pos]
            self.update()

    def mouseMoveEvent(self, event):
        if self.current_interval is not None:
            # Update the end point while dragging
            self.current_interval[1] = event.position().x()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.current_interval is not None:
            # Finalize the interval
            start_x = min(self.current_interval[0], self.current_interval[1])
            end_x = max(self.current_interval[0], self.current_interval[1])

            # Only add if it has some length
            if end_x - start_x > 2:
                self.intervals.append((start_x, end_x, self.current_interval[2]))
                self.next_y_pos += self.y_spacing

            self.current_interval = None
            self.update()

            # ... (inside mouseReleaseEvent)
            self.current_interval = None
            self.update()

            # Emit the updated list of intervals
            self.intervals_updated.emit(self.intervals)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(QColor(41, 128, 185), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)

        # 1. Define this OUTSIDE and BEFORE the loop
        canvas_width = self.width()

        # 2. Draw finalized intervals
        for start_x, end_x, y in self.intervals:
            painter.drawLine(QPointF(start_x, y), QPointF(end_x, y))
            if getattr(self, 'is_periodic', False) and end_x > canvas_width:
                painter.drawLine(QPointF(0, y), QPointF(end_x - canvas_width, y))

        # 3. Draw the interval currently being dragged
        if self.current_interval is not None:
            active_pen = QPen(QColor(41, 128, 185, 150), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(active_pen)

            start_x = min(self.current_interval[0], self.current_interval[1])
            end_x = max(self.current_interval[0], self.current_interval[1])
            y = self.current_interval[2]

            painter.drawLine(QPointF(start_x, y), QPointF(end_x, y))

            if getattr(self, 'is_periodic', False) and end_x > canvas_width:
                painter.drawLine(QPointF(0, y), QPointF(end_x - canvas_width, y))

    def undo_last(self):
        if self.intervals:
            self.intervals.pop()
            self.next_y_pos -= self.y_spacing
            self.update()  # Redraws the drawing canvas
            self.intervals_updated.emit(self.intervals)  # Updates the graph

    def clear_canvas(self):
        self.intervals.clear()
        self.next_y_pos = 30
        self.update()
        self.intervals_updated.emit(self.intervals)

    def set_intervals(self, interval_data):
        """
        Populates the canvas with a list of intervals.
        interval_data: List of tuples (start_x, end_x, y_pos)
        """
        self.intervals = interval_data
        # Set the next drawing height below the last interval
        if interval_data:
            self.next_y_pos = max(i[2] for i in interval_data) + self.y_spacing
        else:
            self.next_y_pos = 30
        self.update()
        # Note: We do NOT emit the signal here, because we want the graph
        # to remain hidden until the user clicks "Reveal".

class GraphCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.update_graph([])  # Initialize empty

    def update_graph(self, intervals, is_periodic=False, domain_width=1.0):
        self.axes.clear()
        G = nx.Graph()
        n = len(intervals)

        # Add nodes
        for i in range(n):
            G.add_node(i)

        # Helper to check intersection
            # Helper to check intersection
            def intersect(i1, i2):
                s1, e1 = min(i1[:2]), max(i1[:2])
                s2, e2 = min(i2[:2]), max(i2[:2])

                if not is_periodic or domain_width <= 0:
                    return max(s1, s2) <= min(e1, e2)

                # Normalize coordinates to [0.0, ... ]
                s1, e1 = s1 / domain_width, e1 / domain_width
                s2, e2 = s2 / domain_width, e2 / domain_width

                # Helper to split wrapped intervals into sub-intervals
                def get_sub_intervals(start, end):
                    if end > 1.0:
                        return [(start, 1.0), (0.0, end - 1.0)]
                    return [(start, end)]

                subs1 = get_sub_intervals(s1, e1)
                subs2 = get_sub_intervals(s2, e2)

                # If ANY sub-interval of 1 overlaps with ANY sub-interval of 2, they intersect
                for a, b in subs1:
                    for c, d in subs2:
                        if max(a, c) <= min(b, d):
                            return True
                return False

        # Build Edges
        # Note: For the "Periodic" mode to be fully mathematically accurate
        # with wrapping intervals (e.g. 0.9 to 0.1), we need to know the Domain Width.
        # Since we are drawing in pixels, we'll use the max pixel width as the domain.

        for i in range(n):
            for j in range(i + 1, n):
                if intersect(intervals[i], intervals[j]):
                    G.add_edge(i, j)
                elif is_periodic:
                    # Check the wrap-around case:
                    # If interval A is near Left edge and B is near Right edge
                    # Map pixels to 0-1 range
                    if domain_width > 0:
                        s1, e1 = min(intervals[i][:2]), max(intervals[i][:2])
                        s2, e2 = min(intervals[j][:2]), max(intervals[j][:2])

                        # Normalize to 0-1
                        n_s1, n_e1 = s1 / domain_width, e1 / domain_width
                        n_s2, n_e2 = s2 / domain_width, e2 / domain_width

                        # Gap check: Is the gap between them covered?
                        # Actually, easiest is: shift one by +1.0 and check overlap
                        if max(n_s1, n_s2 - 1.0) <= min(n_e1, n_e2 - 1.0) or \
                                max(n_s1 - 1.0, n_s2) <= min(n_e1 - 1.0, n_e2):
                            G.add_edge(i, j)

        # Draw
        if n > 0:
            # Use circular layout if periodic, spring otherwise
            pos = nx.circular_layout(G) if is_periodic else nx.spring_layout(G, seed=42)
            nx.draw(G, pos, ax=self.axes, with_labels=True,
                    node_color='lightgreen' if is_periodic else 'lightblue',
                    edge_color='gray', node_size=500, font_weight='bold')
        else:
            self.axes.text(0.5, 0.5, 'Graph Hidden\n(Click Reveal)' if n > 0 else 'No Intervals',
                           horizontalalignment='center', verticalalignment='center')

        self.axes.set_axis_off()
        self.draw()


class SimDashboardCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(10, 8), dpi=100)
        # Create a 3x3 grid of subplots
        self.axes = self.fig.subplots(3, 3)
        self.fig.tight_layout(pad=3.0)
        super().__init__(self.fig)
        self.setParent(parent)

        self.titles = [
            "1. Connected Components", "2. Degree Distribution", "3. Giant Component Size",
            "4. Max Clique Size", "5. Independence Number", "6. Graph Density",
            "7. Clustering Coefficient", "8. Domain Coverage", "9. Component Diameter"
        ]
        self.clear_dashboard()

    def clear_dashboard(self):
        """Resets all 9 plots."""
        for i, ax in enumerate(self.axes.flatten()):
            ax.clear()
            ax.set_title(self.titles[i], fontsize=10)
            ax.tick_params(axis='both', which='major', labelsize=8)
        self.draw()

    def update_dashboard(self, results_dict):
        """Updates the histograms with the simulation results."""
        self.clear_dashboard()
        for i, ax in enumerate(self.axes.flatten()):
            if i in results_dict and len(results_dict[i]) > 0:
                data = results_dict[i]

                # Bulletproof bin calculation (minimum 3 bins to avoid matplotlib crashes)
                unique_vals = len(set(data))
                bins = min(20, max(3, unique_vals)) if not isinstance(data[0], float) else 'auto'

                try:
                    ax.hist(data, bins=bins, color='steelblue', edgecolor='black', alpha=0.7)
                    ax.set_title(self.titles[i], fontsize=10)

                    # Add a mean line
                    mean_val = np.mean(data)
                    ax.axvline(mean_val, color='red', linestyle='dashed', linewidth=1)
                except Exception as e:
                    print(f"Error plotting graph {i}: {e}")

        self.fig.tight_layout(pad=3.0)
        self.draw()


from PySide6.QtCore import QThread, Signal
import time


class SimulationWorker(QThread):
    finished = Signal(object)
    progress = Signal(int)

    def __init__(self, n, dist_type, mean_length, num_graphs, is_periodic):
        super().__init__()
        self.n = n
        self.dist_type = dist_type
        self.mean_length = mean_length
        self.num_graphs = num_graphs
        self.is_periodic = is_periodic

    def run(self):
        import multiprocessing
        # Break the total workload into batches
        cores = max(1, multiprocessing.cpu_count() - 1)
        batch_size = 500
        num_batches = math.ceil(self.num_graphs / batch_size)

        # Prepare the combined results dictionary
        final_results = {i: [] for i in range(9)}

        # Create identical arguments for each batch
        args = (batch_size, self.n, self.dist_type, self.mean_length, self.is_periodic)
        batch_args = [args for _ in range(num_batches)]

        batches_completed = 0

        # Spin up the parallel processes
        with concurrent.futures.ProcessPoolExecutor(max_workers=cores) as executor:
            for batch_result in executor.map(simulate_batch, batch_args):
                # Merge the batch results into the final results
                for i in range(9):
                    final_results[i].extend(batch_result[i])

                batches_completed += 1
                # Emit progress percentage
                self.progress.emit(int((batches_completed / num_batches) * 100))

        # Trim excess if num_graphs wasn't perfectly divisible by batch_size
        for i in range(9):
            final_results[i] = final_results[i][:self.num_graphs]

        self.finished.emit(final_results)

class IntervalGraphApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Interval Graph Explorer")
        self.resize(1000, 700)

        # Central Widget and Main Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # --- Global Controls ---
        global_group = QGroupBox("Global Settings")
        global_layout = QHBoxLayout()

        self.graph_type_combo = QComboBox()
        self.graph_type_combo.addItems(["Conventional [0,1]", "Periodic (R mod 1)"])
        self.graph_type_combo.currentTextChanged.connect(self.update_global_domain)
        global_layout.addWidget(QLabel("Domain Type:"))
        global_layout.addWidget(self.graph_type_combo)
        global_layout.addStretch()

        global_group.setLayout(global_layout)
        main_layout.addWidget(global_group)

        # --- Tabs ---
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        self.setup_area_1()
        self.setup_area_2()
        self.setup_area_3()

    def setup_area_1(self):
        """Area 1: Manual Drawing"""
        tab = QWidget()
        layout = QHBoxLayout(tab)

        # Left panel: Canvas + Buttons
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)  # Keeps things visually tight

        self.a1_drawing_canvas = IntervalDrawingCanvas()

        # Create the buttons and their layout
        controls_layout = QHBoxLayout()
        self.undo_btn = QPushButton("Undo Last")
        self.clear_btn = QPushButton("Clear Canvas")
        controls_layout.addWidget(self.undo_btn)
        controls_layout.addWidget(self.clear_btn)

        left_layout.addWidget(self.a1_drawing_canvas)
        left_layout.addLayout(controls_layout)

        # Right panel: Graph View
        self.a1_graph_view = GraphCanvas()

        # Connections
        # Lambda to capture current state of the combobox
        self.a1_drawing_canvas.intervals_updated.connect(
            lambda intervals: self.a1_graph_view.update_graph(
                intervals,
                is_periodic="Periodic" in self.graph_type_combo.currentText(),
                domain_width=self.a1_drawing_canvas.width()
            )
        )
        self.undo_btn.clicked.connect(self.a1_drawing_canvas.undo_last)
        self.clear_btn.clicked.connect(self.a1_drawing_canvas.clear_canvas)

        # Add to main tab layout
        layout.addWidget(left_panel, stretch=1)
        layout.addWidget(self.a1_graph_view, stretch=1)

        self.tabs.addTab(tab, "1. Manual Construction")

    def setup_area_2(self):
        """Area 2: Random Generation with Reveal"""
        tab = QWidget()
        layout = QHBoxLayout(tab)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # --- New Controls Group ---
        controls_group = QGroupBox("Generation Parameters")
        controls_box = QVBoxLayout()

        # N Slider (Integer: 5 to 50)
        n_layout, self.a2_n_slider = self.create_labeled_slider("Number of Intervals (N):", 3, 8, 5)
        controls_box.addLayout(n_layout)

        # Distribution Dropdown
        dist_layout = QHBoxLayout()
        dist_layout.addWidget(QLabel("Distribution:"))
        self.a2_dist_combo = QComboBox()
        self.a2_dist_combo.addItems(["Exponential", "Gamma"])
        dist_layout.addWidget(self.a2_dist_combo)
        dist_layout.addStretch()
        controls_box.addLayout(dist_layout)

        # Lambda/Mean Slider (Integer 1 to 50, mapped to 0.01 to 0.50 float later)
        param_layout, self.a2_param_slider = self.create_labeled_slider("Mean Length %:", 1, 50, 10, "{}%")
        controls_box.addLayout(param_layout)

        controls_group.setLayout(controls_box)
        left_layout.addWidget(controls_group)
        # --------------------------

        self.a2_drawing_canvas = IntervalDrawingCanvas()
        self.a2_drawing_canvas.setDisabled(True)

        btn_layout = QHBoxLayout()
        self.generate_btn = QPushButton("Generate Random Set")
        self.reveal_btn = QPushButton("Reveal Graph")
        btn_layout.addWidget(self.generate_btn)
        btn_layout.addWidget(self.reveal_btn)

        left_layout.addWidget(self.a2_drawing_canvas)
        left_layout.addLayout(btn_layout)

        self.a2_graph_view = GraphCanvas()

        layout.addWidget(left_panel, stretch=1)
        layout.addWidget(self.a2_graph_view, stretch=1)

        self.generate_btn.clicked.connect(self.generate_random_intervals)
        self.reveal_btn.clicked.connect(self.reveal_hidden_graph)

        self.tabs.addTab(tab, "2. Guess the Graph")

    def update_global_domain(self):
        """Syncs the visual wrapping state with the global combobox."""
        is_periodic = "Periodic" in self.graph_type_combo.currentText()

        # 1. Update the flags on both drawing canvases
        self.a1_drawing_canvas.is_periodic = is_periodic
        self.a2_drawing_canvas.is_periodic = is_periodic

        # 2. Force visual redraws
        self.a1_drawing_canvas.update()
        self.a2_drawing_canvas.update()

        # 3. Trigger Tab 1's graph to recalculate its math immediately
        self.a1_drawing_canvas.intervals_updated.emit(self.a1_drawing_canvas.intervals)

    def create_labeled_slider(self, title, min_val, max_val, default_val, format_str="{}"):
        """Creates a layout with a label, a slider, and a dynamic value readout."""
        layout = QHBoxLayout()
        title_label = QLabel(title)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(default_val)

        value_label = QLabel(format_str.format(default_val))
        value_label.setMinimumWidth(40)  # Keep layout from jumping

        # Connect slider movement to the label text
        slider.valueChanged.connect(lambda v: value_label.setText(format_str.format(v)))

        layout.addWidget(title_label)
        layout.addWidget(slider)
        layout.addWidget(value_label)

        return layout, slider

    def generate_random_intervals(self):
        """Generates random intervals for Tab 2 based on UI parameters."""
        try:
            width = self.a2_drawing_canvas.width()
            if width <= 0: width = 600

            # 1. Grab values from the new UI controls
            n = self.a2_n_slider.value()
            dist_type = self.a2_dist_combo.currentText()
            mean_length = self.a2_param_slider.value() / 100.0  # Convert 10% to 0.10

            new_intervals = []
            current_y = 30
            y_spacing = max(10, min(30, int(400 / n)))  # Scale vertical spacing so they fit on canvas

            for _ in range(n):
                start_val = np.random.uniform(0, 1)

                # 2. Apply chosen distribution
                if dist_type == "Exponential":
                    length_val = np.random.exponential(scale=mean_length)
                else:  # Gamma
                    # For Gamma, mean = shape * scale.
                    # Let's fix shape (k) to 2.0 for a distinct look from Exponential
                    shape_k = 2.0
                    scale_theta = mean_length / shape_k
                    length_val = np.random.gamma(shape=shape_k, scale=scale_theta)

                # We wrap or clip visually based on global setting
                is_periodic = "Periodic" in self.graph_type_combo.currentText()
                if not is_periodic:
                    end_val = min(start_val + length_val, 1.0)
                else:
                    end_val = start_val + length_val
                    # Note: We let it draw off-screen for now, but the mathematical
                    # intersection logic in GraphCanvas will handle the R mod 1 logic.

                px_start = start_val * width
                px_end = end_val * width

                new_intervals.append((px_start, px_end, current_y))
                current_y += y_spacing

            self.a2_drawing_canvas.set_intervals(new_intervals)
            self.a2_graph_view.update_graph([])
            self.current_random_intervals = new_intervals

        except Exception as e:
            print(f"Error generating intervals: {e}")

    def reveal_hidden_graph(self):
        """Reveals the graph for the current random intervals."""
        if hasattr(self, 'current_random_intervals'):
            is_periodic = "Periodic" in self.graph_type_combo.currentText()
            # Pass the canvas width as the domain width for normalization
            domain_width = self.a2_drawing_canvas.width()

            self.a2_graph_view.update_graph(
                self.current_random_intervals,
                is_periodic=is_periodic,
                domain_width=domain_width
            )

    def start_simulation(self):
        self.run_sim_btn.setDisabled(True)
        self.a3_progress.setValue(0)
        self.a3_plot_view.clear_dashboard()

        n = self.a3_n_slider.value()
        dist_type = self.a3_dist_combo.currentText()
        mean_length = self.a3_lambda_slider.value() / 100.0
        num_graphs = self.a3_sim_slider.value()
        is_periodic = "Periodic" in self.graph_type_combo.currentText()

        self.worker = SimulationWorker(n, dist_type, mean_length, num_graphs, is_periodic)
        self.worker.progress.connect(self.a3_progress.setValue)
        self.worker.finished.connect(self.handle_simulation_results)
        self.worker.start()

    def handle_simulation_results(self, results):
        self.a3_plot_view.update_dashboard(results)
        self.run_sim_btn.setDisabled(False)

    def setup_area_3(self):
        """Area 3: Statistical Simulation"""
        tab = QWidget()
        layout = QHBoxLayout(tab)

        # Simulation Controls
        controls_group = QGroupBox("Simulation Parameters")
        controls_layout = QVBoxLayout()

        # N Slider (Integer: 10 to 500)
        n_layout, self.a3_n_slider = self.create_labeled_slider("Number of Intervals (N):", 10, 500, 50)
        controls_layout.addLayout(n_layout)

        # Distribution Dropdown
        dist_layout = QHBoxLayout()
        dist_layout.addWidget(QLabel("Distribution:"))
        self.a3_dist_combo = QComboBox()
        self.a3_dist_combo.addItems(["Exponential", "Gamma"])
        dist_layout.addWidget(self.a3_dist_combo)
        dist_layout.addStretch()
        controls_layout.addLayout(dist_layout)

        # Lambda Slider (Mapped to a rate parameter later)
        lambda_layout, self.a3_lambda_slider = self.create_labeled_slider("\u03BB (Rate) / Shape:", 1, 100, 10)
        controls_layout.addLayout(lambda_layout)

        # Number of Graphs to Simulate
        sim_layout, self.a3_sim_slider = self.create_labeled_slider("Graphs per Sim:", 1000, 50000, 10000)
        controls_layout.addLayout(sim_layout)

        self.run_sim_btn = QPushButton("Run Simulation")
        controls_layout.addWidget(self.run_sim_btn)

        controls_group.setLayout(controls_layout)

        # Plot Area
        self.a3_plot_view = SimDashboardCanvas()

        # Progress Bar
        from PySide6.QtWidgets import QProgressBar
        self.a3_progress = QProgressBar()
        self.a3_progress.setRange(0, 100)
        self.a3_progress.setValue(0)
        controls_layout.addWidget(self.a3_progress)

        layout.addWidget(controls_group, stretch=1)
        layout.addWidget(self.a3_plot_view, stretch=3)

        self.run_sim_btn.clicked.connect(self.start_simulation)

        self.tabs.addTab(tab, "3. Statistical Simulation")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IntervalGraphApp()
    window.show()
    sys.exit(app.exec())