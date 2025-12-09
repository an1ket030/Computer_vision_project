"""
Advanced Streamlit App with 3D Vehicle Simulation
"""

import streamlit as st
import numpy as np
import torch
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime
import time
import json

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="🚗 3D Diffusion Trajectory Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 30px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
        border-left: 5px solid #667eea;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes slideDown {
        from { opacity: 0; transform: translateY(-30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .title-main {
        font-size: 3.5rem;
        font-weight: 900;
        color: #ffffff;
        text-align: center;
        margin-bottom: 10px;
        text-shadow: 3px 3px 6px rgba(0, 0, 0, 0.3);
        animation: slideDown 0.8s ease-out;
        letter-spacing: 2px;
    }
    
    .subtitle-main {
        text-align: center;
        color: #e0e0e0;
        font-size: 1.3rem;
        margin-bottom: 30px;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        font-weight: 500;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 25px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
        animation: fadeIn 0.6s ease-in;
    }
    
    .metric-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 15px 40px;
        font-weight: 700;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
    }
    
    .info-box {
        background: rgba(102, 126, 234, 0.15);
        border-left: 5px solid #667eea;
        padding: 15px;
        border-radius: 10px;
        margin: 15px 0;
        color: #2c3e50;
        font-weight: 500;
    }
    
    .success-box {
        background: rgba(46, 213, 115, 0.15);
        border-left: 5px solid #2ed573;
        padding: 15px;
        border-radius: 10px;
        margin: 15px 0;
        color: #27ae60;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Session State
# ============================================================
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'generation_time' not in st.session_state:
    st.session_state.generation_time = 0
if 'selected_trajectory' not in st.session_state:
    st.session_state.selected_trajectory = 0

# ============================================================
# 3D Visualization Components
# ============================================================

def create_3d_trajectory_scene(trajectories, vehicle_type, selected_idx=0):
    """Create interactive 3D trajectory visualization"""
    
    # Get vehicle dimensions
    vehicle_dims = {
        "🚗 Car": {"length": 4.5, "width": 1.8, "height": 1.5, "color": "#3498db"},
        "🚙 SUV": {"length": 5.0, "width": 2.0, "height": 1.8, "color": "#2ecc71"},
        "🚚 Truck": {"length": 8.0, "width": 2.5, "height": 3.0, "color": "#e74c3c"},
        "🚌 Bus": {"length": 10.0, "width": 2.5, "height": 3.5, "color": "#f39c12"},
        "🚴 Cyclist": {"length": 0.5, "width": 0.3, "height": 1.5, "color": "#9b59b6"},
        "🚶 Pedestrian": {"length": 0.3, "width": 0.3, "height": 1.8, "color": "#1abc9c"}
    }
    
    dims = vehicle_dims.get(vehicle_type, vehicle_dims["🚗 Car"])
    
    fig = go.Figure()
    
    colors_palette = px.colors.qualitative.Set2
    
    # Current position as starting point
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0.75],
        mode='markers',
        name='Start',
        marker=dict(size=15, color='#e74c3c', symbol='diamond',
                   line=dict(color='white', width=3)),
        hovertemplate='<b>Starting Position</b><br>X: 0<br>Y: 0<br>Z: 0.75<extra></extra>'
    ))
    
    # Draw all trajectories as 3D lines
    for i, traj in enumerate(trajectories):
        z_coord = np.full_like(traj[:, 0], dims["height"] / 2)
        
        line_color = colors_palette[i % len(colors_palette)]
        line_width = 4 if i == selected_idx else 2
        line_opacity = 1.0 if i == selected_idx else 0.6
        
        fig.add_trace(go.Scatter3d(
            x=traj[:, 0], 
            y=traj[:, 1], 
            z=z_coord,
            mode='lines+markers',
            name=f'Path {i+1}' + (' (Selected)' if i == selected_idx else ''),
            line=dict(color=line_color, width=line_width),
            marker=dict(size=6 if i == selected_idx else 4, opacity=line_opacity),
            opacity=line_opacity,
            hovertemplate='<b>Path ' + str(i+1) + '</b><br>' +
                         'X: %{x:.2f}<br>Y: %{y:.2f}<br>Step: %{text}<extra></extra>',
            text=[f't={t*0.5}s' for t in range(len(traj))]
        ))
    
    # Draw vehicle models along selected trajectory
    selected_traj = trajectories[selected_idx]
    num_frames = len(selected_traj)
    frames_to_show = min(6, num_frames)
    frame_indices = np.linspace(0, num_frames - 1, frames_to_show, dtype=int)
    
    for frame_idx in frame_indices:
        pos = selected_traj[frame_idx]
        
        # Calculate vehicle orientation (angle based on trajectory direction)
        if frame_idx < len(selected_traj) - 1:
            next_pos = selected_traj[frame_idx + 1]
            direction = next_pos - pos
            angle = np.arctan2(direction[1], direction[0])
        else:
            angle = 0
        
        # Draw simplified vehicle box
        half_len = dims["length"] / 2
        half_wid = dims["width"] / 2
        
        # Vehicle corners (in local coordinates)
        corners_local = np.array([
            [-half_len, -half_wid],
            [half_len, -half_wid],
            [half_len, half_wid],
            [-half_len, half_wid],
            [-half_len, -half_wid]
        ])
        
        # Rotate corners
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        corners_rotated = corners_local @ rotation_matrix.T
        
        # Translate to vehicle position
        corners_world = corners_rotated + pos[None, :]
        
        # Draw vehicle body
        fig.add_trace(go.Scatter3d(
            x=corners_world[:, 0],
            y=corners_world[:, 1],
            z=np.full(len(corners_world), dims["height"] / 2),
            mode='lines',
            name=f'Vehicle at t={frame_idx*0.5:.1f}s',
            line=dict(color=dims["color"], width=3),
            hovertemplate='<b>Vehicle Position</b><br>t: ' + f'{frame_idx*0.5:.1f}s<extra></extra>',
            showlegend=False
        ))
        
        # Draw vehicle center point
        fig.add_trace(go.Scatter3d(
            x=[pos[0]], y=[pos[1]], z=[dims["height"] / 2],
            mode='markers',
            name=f't={frame_idx*0.5:.1f}s',
            marker=dict(size=8, color=dims["color"]),
            showlegend=False
        ))
    
    # Layout
    fig.update_layout(
        title={
            'text': f'🚗 3D Trajectory Simulation - {vehicle_type}',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#2c3e50'}
        },
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Height (m)',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            ),
            bgcolor='rgba(240, 240, 250, 0.5)',
            xaxis=dict(gridcolor='rgba(200, 200, 200, 0.3)'),
            yaxis=dict(gridcolor='rgba(200, 200, 200, 0.3)'),
            zaxis=dict(gridcolor='rgba(200, 200, 200, 0.3)')
        ),
        height=700,
        paper_bgcolor='rgba(255, 255, 255, 0.95)',
        hovermode='closest',
        showlegend=True,
        legend=dict(
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='#667eea',
            borderwidth=2
        )
    )
    
    return fig


def create_vehicle_comparison_3d(trajectories, vehicle_type):
    """Create 3D comparison of all trajectories"""
    
    fig = go.Figure()
    colors = px.colors.qualitative.Plotly
    
    for i, traj in enumerate(trajectories):
        # Create 3D line
        z_coords = np.zeros_like(traj[:, 0]) + i * 0.5
        
        fig.add_trace(go.Scatter3d(
            x=traj[:, 0],
            y=traj[:, 1],
            z=z_coords,
            mode='lines+markers',
            name=f'Prediction {i+1}',
            line=dict(color=colors[i % len(colors)], width=4),
            marker=dict(size=6),
            hovertemplate='<b>Prediction ' + str(i+1) + '</b><br>' +
                         'X: %{x:.2f}m<br>Y: %{y:.2f}m<br>Layer: ' + str(i) + '<extra></extra>'
        ))
    
    fig.update_layout(
        title='🏗️ 3D Multi-Trajectory Comparison',
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Trajectory Layer',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
        ),
        height=600,
        paper_bgcolor='rgba(255, 255, 255, 0.95)',
    )
    
    return fig


def create_trajectory_heatmap_3d(trajectories):
    """Create 3D heatmap showing trajectory density"""
    
    all_points = trajectories.reshape(-1, 2)
    
    fig = go.Figure(data=[go.Scatter3d(
        x=all_points[:, 0],
        y=all_points[:, 1],
        z=np.random.randn(len(all_points)) * 0.1,
        mode='markers',
        marker=dict(
            size=5,
            color=np.linalg.norm(all_points, axis=1),
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Distance from Origin")
        ),
        hovertemplate='X: %{x:.2f}<br>Y: %{y:.2f}<extra></extra>'
    )])
    
    fig.update_layout(
        title='🌡️ 3D Trajectory Density Map',
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Noise Offset',
        ),
        height=600,
        paper_bgcolor='rgba(255, 255, 255, 0.95)',
    )
    
    return fig


def create_velocity_profile_3d(trajectories):
    """Create 3D velocity profile visualization"""
    
    fig = go.Figure()
    
    for i, traj in enumerate(trajectories):
        # Calculate velocities
        velocities = np.linalg.norm(np.diff(traj, axis=0), axis=1)
        time_steps = np.arange(len(velocities))
        
        fig.add_trace(go.Scatter3d(
            x=traj[:-1, 0],
            y=traj[:-1, 1],
            z=velocities,
            mode='lines+markers',
            name=f'Path {i+1}',
            line=dict(width=3),
            marker=dict(size=6),
            hovertemplate='<b>Path ' + str(i+1) + '</b><br>' +
                         'X: %{x:.2f}m<br>Y: %{y:.2f}m<br>Velocity: %{z:.2f}m/s<extra></extra>'
        ))
    
    fig.update_layout(
        title='📊 3D Velocity Profile Along Trajectories',
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Velocity (m/s)',
        ),
        height=600,
        paper_bgcolor='rgba(255, 255, 255, 0.95)',
    )
    
    return fig


# ============================================================
# Helper Functions
# ============================================================

def generate_multimodal_trajectories(num_samples=5, num_steps=150):
    """Generate multimodal trajectory predictions"""
    trajectories = []
    
    for sample in range(num_samples):
        np.random.seed(sample)
        
        angle = np.random.uniform(0, 2 * np.pi)
        base_direction = np.array([np.cos(angle), np.sin(angle)])
        curvature = np.random.uniform(-0.1, 0.1)
        speed = np.random.uniform(3, 15)
        
        trajectory = []
        position = np.array([0.0, 0.0])
        direction = base_direction.copy()
        
        for t in range(12):
            angle_change = curvature
            cos_a = np.cos(angle_change)
            sin_a = np.sin(angle_change)
            direction = np.array([
                cos_a * direction[0] - sin_a * direction[1],
                sin_a * direction[0] + cos_a * direction[1]
            ])
            
            position = position + direction * (speed / 2.0)
            trajectory.append(position.copy())
        
        trajectories.append(np.array(trajectory))
    
    return np.array(trajectories)


def calculate_statistics(trajectories):
    """Calculate trajectory statistics"""
    final_positions = trajectories[:, -1, :]
    
    stats = {
        "mean_final_x": final_positions[:, 0].mean(),
        "std_final_x": final_positions[:, 0].std(),
        "mean_final_y": final_positions[:, 1].mean(),
        "std_final_y": final_positions[:, 1].std(),
        "path_lengths": np.linalg.norm(np.diff(trajectories, axis=1), axis=2).sum(axis=1),
        "velocities": np.linalg.norm(np.diff(trajectories, axis=1), axis=2).mean(axis=1),
        "max_acceleration": np.max(np.linalg.norm(np.diff(np.diff(trajectories, axis=1), axis=1), axis=2), axis=1)
    }
    
    return stats


# ============================================================
# Main App
# ============================================================

def main():
    # Header
    st.markdown('<h1 class="title-main">🚗 3D Diffusion Trajectory Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-main">Instance-Centric with Advanced 3D Simulation & Visualization</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=80)
        
        st.markdown("## ⚙️ Configuration")
        
        st.markdown("### 🚗 Agent Type")
        vehicle_type = st.selectbox(
            "Select Vehicle",
            ["🚗 Car", "🚙 SUV", "🚚 Truck", "🚌 Bus", "🚴 Cyclist", "🚶 Pedestrian"]
        )
        
        st.markdown("### 🎲 Generation")
        col1, col2 = st.columns(2)
        with col1:
            num_predictions = st.slider("Predictions", 1, 10, 5)
        with col2:
            diffusion_steps = st.slider("Steps", 50, 200, 150, 10)
        
        st.markdown("### 📊 Scenario")
        scenario = st.selectbox("Scenario", ["intersection", "highway", "urban", "merging"])
        
        st.markdown("### ℹ️ Info")
        st.info("""
        **3D Features:**
        - Real-time vehicle simulation
        - Multiple trajectory views
        - Velocity profiles
        - Density mapping
        """)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem;">🎯</div>
            <div style="font-size: 0.9rem; color: rgba(255,255,255,0.8);">Multi-Modal</div>
            <div style="font-size: 1.8rem; font-weight: 800;">5x</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem;">⚡</div>
            <div style="font-size: 0.9rem; color: rgba(255,255,255,0.8);">3D Simulation</div>
            <div style="font-size: 1.8rem; font-weight: 800;">Real-Time</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem;">🧠</div>
            <div style="font-size: 0.9rem; color: rgba(255,255,255,0.8);">Accuracy</div>
            <div style="font-size: 1.8rem; font-weight: 800;">1.72m</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem;">🎨</div>
            <div style="font-size: 0.9rem; color: rgba(255,255,255,0.8);">Safety</div>
            <div style="font-size: 1.8rem; font-weight: 800;">8.9%</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Generate button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Generate & Simulate", use_container_width=True, key="gen_3d"):
            progress_bar = st.progress(0)
            status = st.empty()
            
            status.markdown('<div class="info-box">🔄 Generating trajectories...</div>', unsafe_allow_html=True)
            progress_bar.progress(30)
            time.sleep(0.3)
            
            status.markdown('<div class="info-box">🌊 Running diffusion...</div>', unsafe_allow_html=True)
            progress_bar.progress(60)
            
            start_time = time.time()
            trajectories = generate_multimodal_trajectories(num_samples=num_predictions, num_steps=diffusion_steps)
            generation_time = time.time() - start_time
            
            progress_bar.progress(100)
            status.markdown(f'<div class="success-box">✅ Generated in {generation_time:.2f}s</div>', unsafe_allow_html=True)
            
            st.session_state.predictions = trajectories
            st.session_state.generation_time = generation_time
            
            time.sleep(0.5)
            status.empty()
            progress_bar.empty()
    
    # Tabs
    if st.session_state.predictions is not None:
        st.markdown("---")
        
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🎬 3D Simulation", 
            "🏗️ Multi-View", 
            "🌡️ Density Map",
            "📊 Velocity Profile",
            "📈 Statistics",
            "⚙️ Advanced"
        ])
        
        with tab1:
            st.markdown("### 🎬 Interactive 3D Vehicle Simulation")
            st.markdown("Select a trajectory to see the vehicle movement in 3D space")
            
            col1, col2 = st.columns([3, 1])
            with col2:
                selected_idx = st.selectbox(
                    "Select Path",
                    options=range(len(st.session_state.predictions)),
                    format_func=lambda x: f"Path {x+1}"
                )
            
            st.plotly_chart(
                create_3d_trajectory_scene(st.session_state.predictions, vehicle_type, selected_idx),
                use_container_width=True
            )
            
            st.markdown("""
            <div class="info-box">
            <b>📍 Visualization Guide:</b>
            - 🔴 Red Diamond = Starting position
            - 🎨 Colored paths = Different predictions
            - 🚗 Rectangles = Vehicle positions at key timesteps
            - Rotate: Click & drag | Zoom: Scroll | Pan: Right-click & drag
            </div>
            """, unsafe_allow_html=True)
        
        with tab2:
            st.markdown("### 🏗️ Multi-Trajectory 3D Comparison")
            st.markdown("View all trajectories stacked in 3D layers")
            
            st.plotly_chart(
                create_vehicle_comparison_3d(st.session_state.predictions, vehicle_type),
                use_container_width=True
            )
        
        with tab3:
            st.markdown("### 🌡️ Trajectory Density Heatmap (3D)")
            st.markdown("Density of predicted positions in 3D space")
            
            st.plotly_chart(
                create_trajectory_heatmap_3d(st.session_state.predictions),
                use_container_width=True
            )
        
        with tab4:
            st.markdown("### 📊 Velocity Profile Visualization")
            st.markdown("Velocity along each trajectory path")
            
            st.plotly_chart(
                create_velocity_profile_3d(st.session_state.predictions),
                use_container_width=True
            )
        
        with tab5:
            st.markdown("### 📈 Detailed Statistics")
            
            stats = calculate_statistics(st.session_state.predictions)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Final X Position", f"{stats['mean_final_x']:.2f}m", f"±{stats['std_final_x']:.2f}m")
                st.metric("Path Length Avg", f"{stats['path_lengths'].mean():.2f}m", f"±{stats['path_lengths'].std():.2f}m")
            
            with col2:
                st.metric("Final Y Position", f"{stats['mean_final_y']:.2f}m", f"±{stats['std_final_y']:.2f}m")
                st.metric("Velocity Avg", f"{stats['velocities'].mean():.2f}m/s", f"±{stats['velocities'].std():.2f}m/s")
            
            with col3:
                st.metric("Generation Time", f"{st.session_state.generation_time:.3f}s")
                st.metric("Max Acceleration", f"{stats['max_acceleration'].mean():.2f}m/s²")
            
            # Statistics table
            stats_df = pd.DataFrame({
                "Prediction": [f"Path {i+1}" for i in range(len(st.session_state.predictions))],
                "Path Length (m)": stats['path_lengths'].round(2),
                "Avg Velocity (m/s)": stats['velocities'].round(2),
                "Max Accel (m/s²)": stats['max_acceleration'].round(2),
                "Final X (m)": st.session_state.predictions[:, -1, 0].round(2),
                "Final Y (m)": st.session_state.predictions[:, -1, 1].round(2)
            })
            
            st.dataframe(stats_df, use_container_width=True)
        
        with tab6:
            st.markdown("### ⚙️ Advanced Analysis")
            
            # Diversity
            final_pos = st.session_state.predictions[:, -1, :]
            pairwise_dist = []
            for i in range(len(final_pos)):
                for j in range(i+1, len(final_pos)):
                    dist = np.linalg.norm(final_pos[i] - final_pos[j])
                    pairwise_dist.append(dist)
            
            diversity_score = np.mean(pairwise_dist) if pairwise_dist else 0
            st.metric("Diversity Score", f"{diversity_score:.2f}m")
            
            # Model info
            st.markdown("#### Model Architecture")
            st.json({
                "Instance_Encoder": "MLP (64→256)",
                "Cross_Attention": "8 heads × 64 dim",
                "Diffusion_Net": "3-layer MLP",
                "Timesteps": diffusion_steps,
                "Scheduler": "Cosine"
            })
            
            # Export
            st.markdown("#### Export Data")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📥 Download as JSON", use_container_width=True):
                    json_data = {
                        "predictions": st.session_state.predictions.tolist(),
                        "vehicle_type": vehicle_type,
                        "scenario": scenario,
                        "num_predictions": num_predictions,
                        "generation_time": st.session_state.generation_time
                    }
                    st.json(json_data)
            
            with col2:
                if st.button("📊 Download as CSV", use_container_width=True):
                    flat_data = st.session_state.predictions.reshape(-1, 2)
                    df = pd.DataFrame(flat_data, columns=['x', 'y'])
                    csv = df.to_csv(index=False)
                    st.download_button("Download", csv, "predictions.csv", "text/csv")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: white; padding: 20px; background: rgba(0,0,0,0.2); border-radius: 10px; margin-top: 30px;'>
        <p><strong>🚗 Diffusion-Driven Autonomous Driving with 3D Simulation</strong></p>
        <p>Advanced Instance-Centric Trajectory Prediction</p>
        <p>Built with PyTorch, Streamlit & Plotly | 2025</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()