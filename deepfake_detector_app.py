"""
Privacy-Preserving Deepfake Detection Desktop Application

A modern desktop GUI for analyzing videos locally without cloud upload.
Features:
- Drag-and-drop video upload
- Real-time processing with progress indicator
- Prediction results with confidence scores
- Grad-CAM heatmap visualization
- Frame-by-frame navigation
"""

import sys
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
from PIL import Image, ImageTk
import numpy as np

# Add src to path
sys.path.insert(0, 'src')

from complete_system import DeepfakeDetectionSystem


class DeepfakeDetectorApp:
    """Main application window."""
    
    def __init__(self, root):
        """Initialize the application."""
        self.root = root
        self.root.title("🔒 Deepfake Detector - Privacy-Preserving AI")
        self.root.geometry("1200x900")  # Made taller
        self.root.resizable(True, True)
        
        # Modern color scheme
        self.colors = {
            'bg': '#1e1e2e',           # Dark background
            'card': '#2a2a3e',         # Card background
            'accent': '#6366f1',       # Indigo accent
            'success': '#10b981',      # Green
            'danger': '#ef4444',       # Red
            'warning': '#f59e0b',      # Orange
            'text': '#e5e7eb',         # Light text
            'text_dim': '#9ca3af',     # Dimmed text
            'border': '#374151'        # Border color
        }
        
        # Configure root background
        self.root.configure(bg=self.colors['bg'])
        
        # State
        self.system = None
        self.current_results = None
        self.current_frame_idx = 0
        self.processing = False
        
        # Configure style
        self.setup_styles()
        
        # Initialize UI
        self.create_ui()
        
        # Initialize system in background
        threading.Thread(target=self.initialize_system, daemon=True).start()
    
    def setup_styles(self):
        """Configure ttk styles for modern look."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('TFrame', background=self.colors['bg'])
        style.configure('Card.TFrame', background=self.colors['card'], relief='flat')
        style.configure('TLabel', background=self.colors['bg'], foreground=self.colors['text'], font=('Helvetica', 10))
        style.configure('Title.TLabel', font=('Helvetica', 24, 'bold'), foreground=self.colors['text'])
        style.configure('Subtitle.TLabel', font=('Helvetica', 11), foreground=self.colors['text_dim'])
        style.configure('Heading.TLabel', font=('Helvetica', 14, 'bold'), foreground=self.colors['text'])
        
        # Button styles
        style.configure('Accent.TButton', 
                       background=self.colors['accent'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       font=('Helvetica', 11, 'bold'),
                       padding=10)
        style.map('Accent.TButton',
                 background=[('active', '#4f46e5')])
        
        # Radio button style
        style.configure('TRadiobutton',
                       background=self.colors['card'],
                       foreground=self.colors['text'],
                       font=('Helvetica', 10))
    
    def create_ui(self):
        """Create the user interface."""
        
        # Main container with padding
        main_frame = tk.Frame(self.root, bg=self.colors['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header
        header_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = ttk.Label(
            header_frame,
            text="🔒 Deepfake Detector",
            style='Title.TLabel'
        )
        title_label.pack()
        
        subtitle_label = ttk.Label(
            header_frame,
            text="Privacy-Preserving AI • All processing happens locally on your device",
            style='Subtitle.TLabel'
        )
        subtitle_label.pack(pady=(5, 0))
        
        # Upload Card
        upload_card = tk.Frame(main_frame, bg=self.colors['card'], relief='flat', bd=0)
        upload_card.pack(fill=tk.X, pady=(0, 15))
        
        upload_inner = tk.Frame(upload_card, bg=self.colors['card'])
        upload_inner.pack(padx=30, pady=25)
        
        # Upload button
        self.upload_btn = tk.Button(
            upload_inner,
            text="📁  Select Video File",
            command=self.select_video,
            bg=self.colors['accent'],
            fg='white',
            font=('Helvetica', 12, 'bold'),
            relief='flat',
            padx=30,
            pady=12,
            cursor='hand2',
            activebackground='#4f46e5',
            activeforeground='white'
        )
        self.upload_btn.pack(pady=(0, 15))
        
        # Settings frame
        settings_frame = tk.Frame(upload_inner, bg=self.colors['card'])
        settings_frame.pack()
        
        settings_label = ttk.Label(
            settings_frame,
            text="Frame Mode:",
            font=('Helvetica', 10, 'bold')
        )
        settings_label.grid(row=0, column=0, padx=(0, 15))
        
        self.frame_mode_var = tk.StringVar(value="60")
        
        radio_frame = tk.Frame(settings_frame, bg=self.colors['card'])
        radio_frame.grid(row=0, column=1)
        
        fast_radio = tk.Radiobutton(
            radio_frame,
            text="⚡ Fast (10 frames, ~0.4s)",
            variable=self.frame_mode_var,
            value="10",
            bg=self.colors['card'],
            fg=self.colors['text'],
            selectcolor=self.colors['bg'],
            activebackground=self.colors['card'],
            activeforeground=self.colors['text'],
            font=('Helvetica', 10),
            cursor='hand2'
        )
        fast_radio.pack(side=tk.LEFT, padx=5)
        
        accurate_radio = tk.Radiobutton(
            radio_frame,
            text="🎯 Accurate (60 frames, ~2.5s)",
            variable=self.frame_mode_var,
            value="60",
            bg=self.colors['card'],
            fg=self.colors['text'],
            selectcolor=self.colors['bg'],
            activebackground=self.colors['card'],
            activeforeground=self.colors['text'],
            font=('Helvetica', 10),
            cursor='hand2'
        )
        accurate_radio.pack(side=tk.LEFT, padx=5)
        
        # Hint
        hint_label = ttk.Label(
            upload_inner,
            text="Supported: MP4, AVI, MOV",
            font=('Helvetica', 9),
            foreground=self.colors['text_dim']
        )
        hint_label.pack(pady=(10, 0))
        
        # Status bar
        status_frame = tk.Frame(main_frame, bg=self.colors['card'], relief='flat')
        status_frame.pack(fill=tk.X, pady=(0, 15))
        
        status_inner = tk.Frame(status_frame, bg=self.colors['card'])
        status_inner.pack(padx=20, pady=12)
        
        status_label_text = ttk.Label(
            status_inner,
            text="Status:",
            font=('Helvetica', 10, 'bold')
        )
        status_label_text.pack(side=tk.LEFT, padx=(0, 10))
        
        self.status_label = ttk.Label(
            status_inner,
            text="Initializing...",
            font=('Helvetica', 10),
            foreground=self.colors['warning']
        )
        self.status_label.pack(side=tk.LEFT)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            main_frame,
            mode='indeterminate',
            length=400
        )
        self.progress.pack(pady=(0, 15))
        
        # Results Card with scrollbar
        results_card = tk.Frame(main_frame, bg=self.colors['card'], relief='flat')
        results_card.pack(fill=tk.BOTH, expand=True)
        
        # Create canvas and scrollbar for scrolling
        canvas = tk.Canvas(results_card, bg=self.colors['card'], highlightthickness=0)
        scrollbar = tk.Scrollbar(results_card, orient="vertical", command=canvas.yview)
        
        results_inner = tk.Frame(canvas, bg=self.colors['card'])
        
        # Configure canvas
        results_inner.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas_window = canvas.create_window((0, 0), window=results_inner, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Center the content when canvas is resized
        def _configure_canvas(event):
            canvas_width = event.width
            canvas.itemconfig(canvas_window, width=canvas_width)
        canvas.bind("<Configure>", _configure_canvas)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True, padx=30, pady=25)
        scrollbar.pack(side="right", fill="y")
        
        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        results_header = ttk.Label(
            results_inner,
            text="Analysis Results",
            style='Heading.TLabel'
        )
        results_header.pack(anchor=tk.W, pady=(0, 15))
        
        # Results display
        self.results_frame = tk.Frame(results_inner, bg=self.colors['card'])
        self.results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Placeholder
        self.placeholder_label = ttk.Label(
            self.results_frame,
            text="No analysis yet. Upload a video to get started.",
            font=('Helvetica', 11),
            foreground=self.colors['text_dim']
        )
        self.placeholder_label.pack(pady=50)
    
    def initialize_system(self):
        """Initialize the detection system."""
        try:
            model_path = "models/best_deepfake_model_reproducible.pth"
            if not os.path.exists(model_path):
                self.root.after(0, lambda: self.show_error(
                    "Model file not found",
                    f"Please ensure {model_path} exists"
                ))
                return
            
            # Initialize with default 60 frames
            self.system = DeepfakeDetectionSystem(model_path, max_frames=60)
            self.root.after(0, lambda: self.status_label.config(
                text="✓ Ready - Select a video to analyze",
                foreground=self.colors['success']
            ))
        except Exception as e:
            self.root.after(0, lambda: self.show_error(
                "Initialization failed",
                str(e)
            ))
    
    def select_video(self):
        """Open file dialog to select video."""
        if self.processing:
            messagebox.showwarning("Processing", "Please wait for current analysis to complete")
            return
        
        if self.system is None:
            messagebox.showwarning("Not Ready", "System is still initializing. Please wait.")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.analyze_video(file_path)
    
    def analyze_video(self, video_path):
        """Analyze the selected video."""
        self.processing = True
        self.upload_btn.config(state='disabled')
        self.status_label.config(text="⏳ Processing video...", foreground=self.colors['warning'])
        self.progress.start()
        
        # Get frame mode
        max_frames = int(self.frame_mode_var.get())
        
        # Reinitialize system with selected frame count
        self.system = DeepfakeDetectionSystem(
            "models/best_deepfake_model_reproducible.pth",
            max_frames=max_frames
        )
        
        # Run analysis in background thread
        thread = threading.Thread(
            target=self._analyze_video_thread,
            args=(video_path,),
            daemon=True
        )
        thread.start()
    
    def _analyze_video_thread(self, video_path):
        """Background thread for video analysis."""
        try:
            # Analyze video
            results = self.system.analyze_video(video_path, output_dir=None)
            
            # Update UI on main thread
            self.root.after(0, lambda: self.display_results(results))
            
        except Exception as e:
            self.root.after(0, lambda: self.show_error(
                "Analysis failed",
                str(e)
            ))
        finally:
            self.root.after(0, self.finish_processing)
    
    def display_results(self, results):
        """Display analysis results."""
        self.current_results = results
        self.current_frame_idx = 0
        
        # Clear placeholder
        self.placeholder_label.pack_forget()
        
        # Clear previous results
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        
        # Create results display
        prediction = results['prediction']
        confidence = results['confidence']
        
        # Prediction card
        pred_frame = tk.Frame(self.results_frame, bg=self.colors['card'], relief='flat')
        pred_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Prediction label with color
        pred_color = self.colors['danger'] if prediction == "FAKE" else self.colors['success']
        pred_icon = "⚠️" if prediction == "FAKE" else "✓"
        
        pred_label = tk.Label(
            pred_frame,
            text=f"{pred_icon} {prediction}",
            font=('Helvetica', 32, 'bold'),
            fg=pred_color,
            bg=self.colors['card']
        )
        pred_label.pack()
        
        # Confidence
        conf_label = tk.Label(
            pred_frame,
            text=f"Confidence: {confidence:.1%}",
            font=('Helvetica', 16),
            fg=self.colors['text'],
            bg=self.colors['card']
        )
        conf_label.pack(pady=(5, 0))
        
        # Probabilities
        prob_frame = tk.Frame(self.results_frame, bg=self.colors['card'])
        prob_frame.pack(fill=tk.X, pady=(0, 20))
        
        fake_prob = results['probabilities']['FAKE']
        real_prob = results['probabilities']['REAL']
        
        # FAKE probability
        fake_frame = tk.Frame(prob_frame, bg=self.colors['card'])
        fake_frame.pack(side=tk.LEFT, expand=True, padx=10)
        
        tk.Label(
            fake_frame,
            text="FAKE",
            font=('Helvetica', 11, 'bold'),
            fg=self.colors['text_dim'],
            bg=self.colors['card']
        ).pack()
        
        tk.Label(
            fake_frame,
            text=f"{fake_prob:.1%}",
            font=('Helvetica', 18, 'bold'),
            fg=self.colors['danger'],
            bg=self.colors['card']
        ).pack()
        
        # REAL probability
        real_frame = tk.Frame(prob_frame, bg=self.colors['card'])
        real_frame.pack(side=tk.LEFT, expand=True, padx=10)
        
        tk.Label(
            real_frame,
            text="REAL",
            font=('Helvetica', 11, 'bold'),
            fg=self.colors['text_dim'],
            bg=self.colors['card']
        ).pack()
        
        tk.Label(
            real_frame,
            text=f"{real_prob:.1%}",
            font=('Helvetica', 18, 'bold'),
            fg=self.colors['success'],
            bg=self.colors['card']
        ).pack()
        
        # Visualization section
        viz_frame = tk.Frame(self.results_frame, bg=self.colors['card'])
        viz_frame.pack(fill=tk.BOTH, expand=True)
        
        # Heatmap label
        heatmap_label = tk.Label(
            viz_frame,
            text="🔥 Grad-CAM Heatmap Visualization",
            font=('Helvetica', 12, 'bold'),
            fg=self.colors['text'],
            bg=self.colors['card']
        )
        heatmap_label.pack(pady=(0, 10))
        
        # Image display container (centered)
        image_container = tk.Frame(viz_frame, bg=self.colors['card'])
        image_container.pack(fill=tk.X, pady=10)
        
        self.image_label = tk.Label(image_container, bg=self.colors['card'])
        self.image_label.pack(anchor=tk.CENTER)
        
        # Navigation controls - ALWAYS VISIBLE
        nav_frame = tk.Frame(viz_frame, bg=self.colors['card'])
        nav_frame.pack(pady=15, fill=tk.X)
        
        # Center the navigation controls
        nav_inner = tk.Frame(nav_frame, bg=self.colors['card'])
        nav_inner.pack()
        
        self.prev_btn = tk.Button(
            nav_inner,
            text="◀ Previous",
            command=self.prev_frame,
            bg=self.colors['accent'],
            fg='white',
            font=('Helvetica', 11, 'bold'),
            relief='flat',
            padx=20,
            pady=10,
            cursor='hand2',
            activebackground='#4f46e5',
            activeforeground='white'
        )
        self.prev_btn.pack(side=tk.LEFT, padx=10)
        
        self.frame_label = tk.Label(
            nav_inner,
            text="Frame: -/-",
            font=('Helvetica', 12, 'bold'),
            fg=self.colors['text'],
            bg=self.colors['card']
        )
        self.frame_label.pack(side=tk.LEFT, padx=30)
        
        self.next_btn = tk.Button(
            nav_inner,
            text="Next ▶",
            command=self.next_frame,
            bg=self.colors['accent'],
            fg='white',
            font=('Helvetica', 11, 'bold'),
            relief='flat',
            padx=20,
            pady=10,
            cursor='hand2',
            activebackground='#4f46e5',
            activeforeground='white'
        )
        self.next_btn.pack(side=tk.LEFT, padx=10)
        
        # Debug: Print confirmation
        print(f"✓ Navigation buttons created. Total frames: {len(results['visualizations'])}")
        
        # Display first frame
        self.show_frame(0)
    
    def show_frame(self, idx):
        """Display a specific frame with heatmap."""
        if self.current_results is None:
            return
        
        visualizations = self.current_results['visualizations']
        if idx < 0 or idx >= len(visualizations):
            return
        
        self.current_frame_idx = idx
        
        # Get visualization
        vis = visualizations[idx]
        
        # Convert to PIL Image
        img = Image.fromarray(vis)
        
        # Resize for display (max 500px width to ensure buttons are visible)
        max_width = 500
        if img.width > max_width:
            ratio = max_width / img.width
            new_size = (max_width, int(img.height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(img)
        
        # Update label
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo  # Keep reference
        
        # Update frame counter
        self.frame_label.config(
            text=f"Frame: {idx + 1}/{len(visualizations)}"
        )
    
    def prev_frame(self):
        """Show previous frame."""
        if self.current_results is None:
            return
        new_idx = max(0, self.current_frame_idx - 1)
        self.show_frame(new_idx)
    
    def next_frame(self):
        """Show next frame."""
        if self.current_results is None:
            return
        max_idx = len(self.current_results['visualizations']) - 1
        new_idx = min(max_idx, self.current_frame_idx + 1)
        self.show_frame(new_idx)
    
    def finish_processing(self):
        """Clean up after processing."""
        self.processing = False
        self.upload_btn.config(state='normal')
        self.progress.stop()
        self.status_label.config(text="✓ Analysis complete", foreground=self.colors['success'])
    
    def show_error(self, title, message):
        """Show error dialog."""
        self.processing = False
        self.upload_btn.config(state='normal')
        self.progress.stop()
        self.status_label.config(text="✗ Error", foreground=self.colors['danger'])
        messagebox.showerror(title, message)


def main():
    """Main entry point."""
    root = tk.Tk()
    app = DeepfakeDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
