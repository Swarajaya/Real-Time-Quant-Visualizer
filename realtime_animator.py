"""
REAL-TIME TRADING SIMULATOR
Live animated visualizations that update like a video!
Watch portfolio performance evolve in real-time
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

class RealTimeTradingSimulator:
    """Simulates real-time trading with animated visualizations"""
    
    def __init__(self, tickers, initial_capital=100000):
        self.tickers = tickers
        self.initial_capital = initial_capital
        self.current_prices = {ticker: np.random.uniform(100, 300) for ticker in tickers}
        self.portfolio_values = []
        self.timestamps = []
        self.positions = {ticker: 0 for ticker in tickers}
        
    def generate_price_tick(self):
        """Generate next price tick for all stocks"""
        for ticker in self.tickers:
            # Random walk with slight upward bias
            change_pct = np.random.normal(0.0002, 0.01)
            self.current_prices[ticker] *= (1 + change_pct)
        
        return self.current_prices.copy()
    
    def create_live_dashboard(self, num_ticks=100):
        """Create animated dashboard with live price updates"""
        
        # Initialize data storage
        price_history = {ticker: [] for ticker in self.tickers}
        timestamps = []
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                '📈 Real-Time Stock Prices',
                '💰 Portfolio Value Over Time',
                '📊 Current Price Distribution',
                '🔥 Price Volatility Heatmap',
                '📉 Returns Distribution',
                '⚡ Trading Volume Simulation'
            ),
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "heatmap"}],
                [{"type": "histogram"}, {"type": "scatter"}]
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.15
        )
        
        # Color scheme for stocks
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', 
                  '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E2']
        
        # Generate animation frames
        frames = []
        
        for tick in range(num_ticks):
            # Generate new prices
            current_time = datetime.now() + timedelta(seconds=tick)
            timestamps.append(current_time)
            prices = self.generate_price_tick()
            
            for ticker in self.tickers:
                price_history[ticker].append(prices[ticker])
            
            # Calculate portfolio value (equal weight)
            portfolio_value = sum(prices.values()) / len(self.tickers) * 1000
            self.portfolio_values.append(portfolio_value)
            
            # Create frame data
            frame_data = []
            
            # 1. Real-time price lines
            for i, ticker in enumerate(self.tickers):
                frame_data.append(
                    go.Scatter(
                        x=timestamps,
                        y=price_history[ticker],
                        mode='lines',
                        name=ticker,
                        line=dict(color=colors[i], width=2),
                        showlegend=(tick == 0)
                    )
                )
            
            # 2. Portfolio value
            frame_data.append(
                go.Scatter(
                    x=timestamps,
                    y=self.portfolio_values,
                    mode='lines',
                    fill='tozeroy',
                    line=dict(color='#2ECC71', width=3),
                    name='Portfolio Value',
                    showlegend=False
                )
            )
            
            # 3. Current prices bar chart
            frame_data.append(
                go.Bar(
                    x=self.tickers,
                    y=[prices[t] for t in self.tickers],
                    marker=dict(color=colors),
                    text=[f'${p:.2f}' for p in [prices[t] for t in self.tickers]],
                    textposition='auto',
                    showlegend=False
                )
            )
            
            # 4. Volatility heatmap
            if len(timestamps) > 10:
                volatilities = []
                for ticker in self.tickers:
                    recent_prices = price_history[ticker][-10:]
                    vol = np.std(recent_prices) / np.mean(recent_prices) * 100
                    volatilities.append(vol)
                
                frame_data.append(
                    go.Heatmap(
                        z=[volatilities],
                        x=self.tickers,
                        y=['Volatility (%)'],
                        colorscale='Reds',
                        showscale=False,
                        text=[[f'{v:.2f}%' for v in volatilities]],
                        texttemplate='%{text}',
                        textfont={"size": 10}
                    )
                )
            
            # 5. Returns histogram
            if len(timestamps) > 1:
                all_returns = []
                for ticker in self.tickers:
                    if len(price_history[ticker]) > 1:
                        returns = np.diff(price_history[ticker]) / price_history[ticker][:-1] * 100
                        all_returns.extend(returns)
                
                frame_data.append(
                    go.Histogram(
                        x=all_returns,
                        nbinsx=30,
                        marker=dict(color='#3498DB'),
                        showlegend=False
                    )
                )
            
            # 6. Volume simulation
            volumes = [np.random.randint(1000000, 10000000) for _ in self.tickers]
            frame_data.append(
                go.Scatter(
                    x=self.tickers,
                    y=volumes,
                    mode='markers',
                    marker=dict(
                        size=[v/100000 for v in volumes],
                        color=colors,
                        opacity=0.6
                    ),
                    showlegend=False
                )
            )
            
            frames.append(go.Frame(data=frame_data, name=str(tick)))
        
        # Add initial data
        for i, ticker in enumerate(self.tickers):
            fig.add_trace(
                go.Scatter(x=[], y=[], mode='lines', name=ticker, 
                          line=dict(color=colors[i], width=2)),
                row=1, col=1
            )
        
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines', name='Portfolio'), row=1, col=2)
        fig.add_trace(go.Bar(x=[], y=[], marker=dict(color=colors)), row=2, col=1)
        fig.add_trace(go.Heatmap(z=[], x=[], y=[]), row=2, col=2)
        fig.add_trace(go.Histogram(x=[]), row=3, col=1)
        fig.add_trace(go.Scatter(x=[], y=[], mode='markers'), row=3, col=2)
        
        # Update layout
        fig.update_xaxes(title_text="Time", row=1, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        
        fig.update_xaxes(title_text="Time", row=1, col=2)
        fig.update_yaxes(title_text="Value ($)", row=1, col=2)
        
        fig.update_xaxes(title_text="Ticker", row=2, col=1)
        fig.update_yaxes(title_text="Price ($)", row=2, col=1)
        
        fig.update_xaxes(title_text="Return (%)", row=3, col=1)
        fig.update_yaxes(title_text="Frequency", row=3, col=1)
        
        fig.update_xaxes(title_text="Ticker", row=3, col=2)
        fig.update_yaxes(title_text="Volume", row=3, col=2)
        
        fig.update_layout(
            title={
                'text': '<b>🔴 LIVE - Real-Time Trading Dashboard</b>',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 24, 'color': '#E74C3C'}
            },
            template='plotly_dark',
            height=1000,
            showlegend=True,
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                        'label': '▶️ Play',
                        'method': 'animate',
                        'args': [None, {
                            'frame': {'duration': 100, 'redraw': True},
                            'fromcurrent': True,
                            'mode': 'immediate',
                            'transition': {'duration': 50}
                        }]
                    },
                    {
                        'label': '⏸️ Pause',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    }
                ],
                'x': 0.1,
                'y': 1.15,
                'xanchor': 'left',
                'yanchor': 'top'
            }],
            sliders=[{
                'active': 0,
                'yanchor': 'top',
                'y': -0.05,
                'xanchor': 'left',
                'currentvalue': {
                    'prefix': 'Tick: ',
                    'visible': True,
                    'xanchor': 'right'
                },
                'pad': {'b': 10, 't': 50},
                'len': 0.9,
                'x': 0.1,
                'steps': [
                    {
                        'args': [[f.name], {
                            'frame': {'duration': 100, 'redraw': True},
                            'mode': 'immediate',
                            'transition': {'duration': 50}
                        }],
                        'method': 'animate',
                        'label': str(k)
                    }
                    for k, f in enumerate(frames)
                ]
            }]
        )
        
        fig.frames = frames
        
        return fig


class AlgorithmicTradingAnimator:
    """Creates animated visualization of algorithmic trading strategies"""
    
    def create_strategy_comparison(self):
        """Animate comparison of different trading strategies"""
        
        # Simulate 200 days of trading
        days = 200
        timestamps = pd.date_range(start='2024-01-01', periods=days, freq='D')
        
        # Base price
        base_price = 100
        price_changes = np.random.normal(0.001, 0.02, days)
        prices = base_price * np.exp(np.cumsum(price_changes))
        
        # Strategy returns
        strategies = {
            'Buy & Hold': prices / base_price * 100,
            'Moving Avg': None,
            'Mean Reversion': None,
            'Momentum': None
        }
        
        # Calculate moving average strategy
        ma_short = pd.Series(prices).rolling(window=10).mean()
        ma_long = pd.Series(prices).rolling(window=30).mean()
        ma_signals = np.where(ma_short > ma_long, 1, 0)
        ma_returns = np.cumprod(1 + np.diff(prices)/prices[:-1] * np.concatenate([[0], ma_signals[:-1]]))
        strategies['Moving Avg'] = np.concatenate([[100], ma_returns * 100])
        
        # Mean reversion strategy
        mean_price = pd.Series(prices).rolling(window=20).mean()
        std_price = pd.Series(prices).rolling(window=20).std()
        z_scores = (prices - mean_price) / std_price
        mr_signals = np.where(z_scores < -1, 1, np.where(z_scores > 1, -1, 0))
        mr_returns = np.cumprod(1 + np.diff(prices)/prices[:-1] * np.concatenate([[0], mr_signals[:-1]]))
        strategies['Mean Reversion'] = np.concatenate([[100], mr_returns * 100])
        
        # Momentum strategy
        momentum = pd.Series(prices).pct_change(10)
        mom_signals = np.where(momentum > 0, 1, 0)
        mom_returns = np.cumprod(1 + np.diff(prices)/prices[:-1] * np.concatenate([[0], mom_signals[:-1]]))
        strategies['Momentum'] = np.concatenate([[100], mom_returns * 100])
        
        # Create animated figure
        fig = go.Figure()
        
        colors = {'Buy & Hold': '#3498DB', 'Moving Avg': '#2ECC71', 
                  'Mean Reversion': '#E74C3C', 'Momentum': '#F39C12'}
        
        frames = []
        for i in range(10, days):
            frame_data = []
            for strategy, values in strategies.items():
                if values is not None:
                    frame_data.append(
                        go.Scatter(
                            x=timestamps[:i],
                            y=values[:i],
                            mode='lines',
                            name=strategy,
                            line=dict(color=colors[strategy], width=3),
                            fill='tonexty' if strategy == 'Buy & Hold' else None
                        )
                    )
            frames.append(go.Frame(data=frame_data, name=str(i)))
        
        # Initial traces
        for strategy in strategies.keys():
            fig.add_trace(
                go.Scatter(
                    x=[],
                    y=[],
                    mode='lines',
                    name=strategy,
                    line=dict(color=colors[strategy], width=3)
                )
            )
        
        fig.frames = frames
        
        fig.update_layout(
            title='<b>⚡ Algorithmic Trading Strategies - Live Comparison</b>',
            xaxis_title='Date',
            yaxis_title='Portfolio Value (Base = 100)',
            template='plotly_dark',
            height=600,
            hovermode='x unified',
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                        'label': '▶️ Play',
                        'method': 'animate',
                        'args': [None, {
                            'frame': {'duration': 50, 'redraw': True},
                            'fromcurrent': True,
                            'mode': 'immediate'
                        }]
                    },
                    {
                        'label': '⏸️ Pause',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate'
                        }]
                    }
                ],
                'x': 0.1,
                'y': 1.15
            }],
            sliders=[{
                'active': 0,
                'yanchor': 'top',
                'y': -0.15,
                'xanchor': 'left',
                'currentvalue': {
                    'prefix': 'Day: ',
                    'visible': True,
                    'xanchor': 'right'
                },
                'pad': {'b': 10, 't': 50},
                'len': 0.9,
                'x': 0.1,
                'steps': [
                    {
                        'args': [[f.name], {
                            'frame': {'duration': 50, 'redraw': True},
                            'mode': 'immediate'
                        }],
                        'method': 'animate',
                        'label': str(k)
                    }
                    for k, f in enumerate(frames)
                ]
            }]
        )
        
        return fig


class MonteCarloSimulator:
    """Monte Carlo simulation with animated paths"""
    
    def create_simulation_animation(self, num_simulations=100, days=252):
        """Create animated Monte Carlo simulation"""
        
        timestamps = list(range(days))
        
        # Generate simulation paths
        paths = []
        for _ in range(num_simulations):
            returns = np.random.normal(0.0003, 0.015, days)
            path = 100 * np.exp(np.cumsum(returns))
            paths.append(path)
        
        paths = np.array(paths)
        
        # Create frames
        frames = []
        for day in range(10, days, 5):
            frame_data = []
            
            # Add all paths
            for i, path in enumerate(paths):
                frame_data.append(
                    go.Scatter(
                        x=timestamps[:day],
                        y=path[:day],
                        mode='lines',
                        line=dict(color='rgba(100, 150, 255, 0.1)', width=1),
                        showlegend=False
                    )
                )
            
            # Add mean path
            mean_path = np.mean(paths[:, :day], axis=0)
            frame_data.append(
                go.Scatter(
                    x=timestamps[:day],
                    y=mean_path,
                    mode='lines',
                    line=dict(color='#E74C3C', width=4),
                    name='Mean Path'
                )
            )
            
            # Add confidence intervals
            percentile_5 = np.percentile(paths[:, :day], 5, axis=0)
            percentile_95 = np.percentile(paths[:, :day], 95, axis=0)
            
            frame_data.append(
                go.Scatter(
                    x=timestamps[:day],
                    y=percentile_95,
                    mode='lines',
                    line=dict(color='rgba(46, 204, 113, 0.3)', width=2),
                    name='95th Percentile',
                    showlegend=(day == 10)
                )
            )
            
            frame_data.append(
                go.Scatter(
                    x=timestamps[:day],
                    y=percentile_5,
                    mode='lines',
                    fill='tonexty',
                    line=dict(color='rgba(46, 204, 113, 0.3)', width=2),
                    name='5th Percentile',
                    showlegend=(day == 10)
                )
            )
            
            frames.append(go.Frame(data=frame_data, name=str(day)))
        
        # Create figure
        fig = go.Figure()
        
        # Add initial empty traces
        for _ in range(num_simulations):
            fig.add_trace(go.Scatter(x=[], y=[], mode='lines', 
                                    line=dict(color='rgba(100, 150, 255, 0.1)', width=1),
                                    showlegend=False))
        
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines', name='Mean Path'))
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines', name='95th Percentile'))
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines', name='5th Percentile'))
        
        fig.frames = frames
        
        fig.update_layout(
            title=f'<b>🎲 Monte Carlo Simulation - {num_simulations} Paths</b>',
            xaxis_title='Trading Days',
            yaxis_title='Portfolio Value',
            template='plotly_dark',
            height=600,
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                        'label': '▶️ Play',
                        'method': 'animate',
                        'args': [None, {
                            'frame': {'duration': 100, 'redraw': True},
                            'fromcurrent': True
                        }]
                    },
                    {
                        'label': '⏸️ Pause',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate'
                        }]
                    }
                ],
                'x': 0.1,
                'y': 1.15
            }],
            sliders=[{
                'active': 0,
                'yanchor': 'top',
                'y': -0.15,
                'currentvalue': {
                    'prefix': 'Day: ',
                    'visible': True
                },
                'len': 0.9,
                'x': 0.1,
                'steps': [
                    {
                        'args': [[f.name], {
                            'frame': {'duration': 100, 'redraw': True},
                            'mode': 'immediate'
                        }],
                        'method': 'animate',
                        'label': f.name
                    }
                    for f in frames
                ]
            }]
        )
        
        return fig
