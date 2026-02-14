"""
Demo Version - Portfolio Optimization with Synthetic Data
No internet required - generates realistic synthetic stock data
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class SyntheticDataGenerator:
    """Generate realistic synthetic stock data"""
    
    @staticmethod
    def generate_stock_prices(ticker, start_date, end_date, initial_price=100):
        """Generate synthetic stock prices using Geometric Brownian Motion"""
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(dates)
        
        # Parameters for different stock types
        params = {
            'AAPL': {'drift': 0.15/252, 'volatility': 0.25/np.sqrt(252)},
            'MSFT': {'drift': 0.18/252, 'volatility': 0.22/np.sqrt(252)},
            'GOOGL': {'drift': 0.16/252, 'volatility': 0.28/np.sqrt(252)},
            'JPM': {'drift': 0.12/252, 'volatility': 0.20/np.sqrt(252)},
            'JNJ': {'drift': 0.08/252, 'volatility': 0.15/np.sqrt(252)},
            'PG': {'drift': 0.07/252, 'volatility': 0.14/np.sqrt(252)},
            'XOM': {'drift': 0.10/252, 'volatility': 0.30/np.sqrt(252)},
            'V': {'drift': 0.14/252, 'volatility': 0.21/np.sqrt(252)}
        }
        
        drift = params.get(ticker, {'drift': 0.10/252, 'volatility': 0.20/np.sqrt(252)})['drift']
        volatility = params.get(ticker, {'drift': 0.10/252, 'volatility': 0.20/np.sqrt(252)})['volatility']
        
        # Geometric Brownian Motion
        daily_returns = np.random.normal(drift, volatility, n_days)
        price_path = initial_price * np.exp(np.cumsum(daily_returns))
        
        return pd.Series(price_path, index=dates)

class PortfolioOptimizer:
    def __init__(self, tickers, start_date, end_date):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.returns = None
        self.mean_returns = None
        self.cov_matrix = None
        
    def fetch_data(self):
        """Generate synthetic stock data"""
        print("Generating synthetic stock data...")
        data = pd.DataFrame()
        
        initial_prices = {
            'AAPL': 150, 'MSFT': 300, 'GOOGL': 140, 'JPM': 150,
            'JNJ': 160, 'PG': 145, 'XOM': 110, 'V': 230
        }
        
        for ticker in self.tickers:
            initial_price = initial_prices.get(ticker, 100)
            data[ticker] = SyntheticDataGenerator.generate_stock_prices(
                ticker, self.start_date, self.end_date, initial_price
            )
                
        self.data = data.dropna()
        self.returns = self.data.pct_change().dropna()
        self.mean_returns = self.returns.mean()
        self.cov_matrix = self.returns.cov()
        
        print(f"Data generated successfully! Shape: {self.data.shape}")
        return self.data
    
    def calculate_portfolio_metrics(self, weights):
        """Calculate portfolio return and risk"""
        portfolio_return = np.sum(self.mean_returns * weights) * 252
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix * 252, weights)))
        return portfolio_return, portfolio_std
    
    def negative_sharpe_ratio(self, weights, risk_free_rate=0.02):
        """Calculate negative Sharpe ratio for optimization"""
        p_return, p_std = self.calculate_portfolio_metrics(weights)
        return -(p_return - risk_free_rate) / p_std
    
    def optimize_portfolio(self, num_portfolios=10000):
        """Generate efficient frontier and find optimal portfolios"""
        print("Optimizing portfolio...")
        num_assets = len(self.tickers)
        
        # Random portfolios for efficient frontier
        results = np.zeros((3, num_portfolios))
        weights_array = []
        
        np.random.seed(42)  # For reproducibility
        for i in range(num_portfolios):
            weights = np.random.random(num_assets)
            weights /= np.sum(weights)
            weights_array.append(weights)
            
            portfolio_return, portfolio_std = self.calculate_portfolio_metrics(weights)
            
            results[0,i] = portfolio_std
            results[1,i] = portfolio_return
            results[2,i] = (portfolio_return - 0.02) / portfolio_std  # Sharpe ratio
        
        # Find optimal portfolios
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_guess = num_assets * [1. / num_assets]
        
        # Maximum Sharpe Ratio Portfolio
        opt_sharpe = minimize(self.negative_sharpe_ratio, initial_guess,
                            method='SLSQP', bounds=bounds, constraints=constraints)
        
        # Minimum Volatility Portfolio
        opt_vol = minimize(lambda w: self.calculate_portfolio_metrics(w)[1],
                          initial_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        
        return {
            'efficient_frontier': results,
            'weights_array': weights_array,
            'max_sharpe_portfolio': {
                'weights': opt_sharpe.x,
                'return': self.calculate_portfolio_metrics(opt_sharpe.x)[0],
                'volatility': self.calculate_portfolio_metrics(opt_sharpe.x)[1],
                'sharpe': -opt_sharpe.fun
            },
            'min_vol_portfolio': {
                'weights': opt_vol.x,
                'return': self.calculate_portfolio_metrics(opt_vol.x)[0],
                'volatility': self.calculate_portfolio_metrics(opt_vol.x)[1],
            }
        }
    
    def calculate_var(self, weights, confidence_level=0.95):
        """Calculate Value at Risk (VaR)"""
        portfolio_return, portfolio_std = self.calculate_portfolio_metrics(weights)
        var = portfolio_std * np.sqrt(1/252) * 1.65  # 95% confidence, daily
        return var
    
    def calculate_technical_indicators(self):
        """Calculate technical indicators for ML features"""
        features = pd.DataFrame()
        
        for ticker in self.tickers:
            # Moving averages
            features[f'{ticker}_MA5'] = self.data[ticker].rolling(window=5).mean()
            features[f'{ticker}_MA20'] = self.data[ticker].rolling(window=20).mean()
            
            # RSI
            delta = self.data[ticker].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            features[f'{ticker}_RSI'] = 100 - (100 / (1 + rs))
            
            # Volatility
            features[f'{ticker}_Volatility'] = self.returns[ticker].rolling(window=20).std()
            
        return features.dropna()
    
    def train_ml_model(self):
        """Train ML model for return prediction"""
        print("Training ML model...")
        features = self.calculate_technical_indicators()
        
        # Prepare target (next day return)
        target = self.returns.shift(-1).mean(axis=1)
        
        # Align features and target
        common_index = features.index.intersection(target.index)
        X = features.loc[common_index]
        y = target.loc[common_index]
        
        # Remove NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest
        model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        train_score = model.score(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)
        
        print(f"ML Model - Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
        
        return {
            'model': model,
            'scaler': scaler,
            'train_score': train_score,
            'test_score': test_score,
            'feature_importance': dict(zip(X.columns, model.feature_importances_))
        }

class PortfolioVisualizer:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        
    def plot_efficient_frontier(self, optimization_results):
        """Create interactive efficient frontier plot"""
        results = optimization_results['efficient_frontier']
        max_sharpe = optimization_results['max_sharpe_portfolio']
        min_vol = optimization_results['min_vol_portfolio']
        
        fig = go.Figure()
        
        # Efficient frontier scatter
        fig.add_trace(go.Scatter(
            x=results[0,:] * 100,
            y=results[1,:] * 100,
            mode='markers',
            marker=dict(
                size=3,
                color=results[2,:],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sharpe Ratio")
            ),
            text=[f'Return: {r*100:.2f}%<br>Risk: {v*100:.2f}%<br>Sharpe: {s:.2f}' 
                  for r, v, s in zip(results[1,:], results[0,:], results[2,:])],
            hovertemplate='%{text}<extra></extra>',
            name='Portfolios'
        ))
        
        # Max Sharpe portfolio
        fig.add_trace(go.Scatter(
            x=[max_sharpe['volatility'] * 100],
            y=[max_sharpe['return'] * 100],
            mode='markers',
            marker=dict(size=20, color='red', symbol='star', line=dict(width=2, color='white')),
            name='Max Sharpe Ratio',
            hovertemplate=f"<b>Max Sharpe Portfolio</b><br>Return: {max_sharpe['return']*100:.2f}%<br>Risk: {max_sharpe['volatility']*100:.2f}%<br>Sharpe: {max_sharpe['sharpe']:.2f}<extra></extra>"
        ))
        
        # Min volatility portfolio
        fig.add_trace(go.Scatter(
            x=[min_vol['volatility'] * 100],
            y=[min_vol['return'] * 100],
            mode='markers',
            marker=dict(size=20, color='green', symbol='diamond', line=dict(width=2, color='white')),
            name='Min Volatility',
            hovertemplate=f"<b>Min Volatility Portfolio</b><br>Return: {min_vol['return']*100:.2f}%<br>Risk: {min_vol['volatility']*100:.2f}%<extra></extra>"
        ))
        
        fig.update_layout(
            title='<b>Efficient Frontier - Portfolio Optimization</b>',
            xaxis_title='Annualized Volatility (%)',
            yaxis_title='Annualized Return (%)',
            template='plotly_dark',
            hovermode='closest',
            height=600,
            font=dict(size=12)
        )
        
        return fig
    
    def plot_portfolio_weights(self, optimization_results):
        """Create portfolio allocation pie charts"""
        max_sharpe = optimization_results['max_sharpe_portfolio']
        min_vol = optimization_results['min_vol_portfolio']
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Max Sharpe Ratio Portfolio', 'Minimum Volatility Portfolio'),
            specs=[[{'type':'pie'}, {'type':'pie'}]]
        )
        
        # Max Sharpe weights
        fig.add_trace(go.Pie(
            labels=self.optimizer.tickers,
            values=max_sharpe['weights'],
            marker=dict(colors=px.colors.qualitative.Set3),
            textposition='inside',
            textinfo='label+percent',
            hovertemplate='<b>%{label}</b><br>Weight: %{value:.2%}<extra></extra>'
        ), row=1, col=1)
        
        # Min Vol weights
        fig.add_trace(go.Pie(
            labels=self.optimizer.tickers,
            values=min_vol['weights'],
            marker=dict(colors=px.colors.qualitative.Pastel),
            textposition='inside',
            textinfo='label+percent',
            hovertemplate='<b>%{label}</b><br>Weight: %{value:.2%}<extra></extra>'
        ), row=1, col=2)
        
        fig.update_layout(
            title='<b>Optimal Portfolio Allocations</b>',
            template='plotly_dark',
            height=500,
            showlegend=False
        )
        
        return fig
    
    def plot_price_history(self):
        """Plot normalized price history"""
        normalized_data = self.optimizer.data / self.optimizer.data.iloc[0] * 100
        
        fig = go.Figure()
        
        for ticker in self.optimizer.tickers:
            fig.add_trace(go.Scatter(
                x=normalized_data.index,
                y=normalized_data[ticker],
                mode='lines',
                name=ticker,
                line=dict(width=2),
                hovertemplate=f'<b>{ticker}</b><br>Date: %{{x}}<br>Value: %{{y:.2f}}<extra></extra>'
            ))
        
        fig.update_layout(
            title='<b>Normalized Stock Price History (Base = 100)</b>',
            xaxis_title='Date',
            yaxis_title='Normalized Price',
            template='plotly_dark',
            hovermode='x unified',
            height=500
        )
        
        return fig
    
    def plot_correlation_matrix(self):
        """Create correlation heatmap"""
        corr_matrix = self.optimizer.returns.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 10},
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='<b>Stock Returns Correlation Matrix</b>',
            template='plotly_dark',
            height=500,
            xaxis={'side': 'bottom'}
        )
        
        return fig
    
    def plot_returns_distribution(self):
        """Plot returns distribution"""
        fig = go.Figure()
        
        for ticker in self.optimizer.tickers:
            fig.add_trace(go.Histogram(
                x=self.optimizer.returns[ticker] * 100,
                name=ticker,
                opacity=0.7,
                nbinsx=50,
                hovertemplate=f'<b>{ticker}</b><br>Return: %{{x:.2f}}%<br>Count: %{{y}}<extra></extra>'
            ))
        
        fig.update_layout(
            title='<b>Daily Returns Distribution</b>',
            xaxis_title='Daily Return (%)',
            yaxis_title='Frequency',
            template='plotly_dark',
            barmode='overlay',
            height=500
        )
        
        return fig
    
    def plot_feature_importance(self, ml_results):
        """Plot ML feature importance"""
        importance = ml_results['feature_importance']
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
        
        features, values = zip(*sorted_importance)
        
        fig = go.Figure(go.Bar(
            x=values,
            y=features,
            orientation='h',
            marker=dict(
                color=values,
                colorscale='Plasma',
                showscale=True,
                colorbar=dict(title="Importance")
            ),
            hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f'<b>ML Feature Importance (R² Score: {ml_results["test_score"]:.4f})</b>',
            xaxis_title='Importance',
            yaxis_title='Feature',
            template='plotly_dark',
            height=600
        )
        
        return fig
    
    def create_dashboard(self, optimization_results, ml_results):
        """Create comprehensive dashboard"""
        print("\n" + "="*80)
        print("PORTFOLIO OPTIMIZATION & RISK ANALYSIS DASHBOARD")
        print("="*80)
        
        max_sharpe = optimization_results['max_sharpe_portfolio']
        min_vol = optimization_results['min_vol_portfolio']
        
        print("\n📊 OPTIMAL PORTFOLIOS SUMMARY:")
        print("-" * 80)
        print(f"\n🌟 Maximum Sharpe Ratio Portfolio:")
        print(f"   Expected Annual Return: {max_sharpe['return']*100:.2f}%")
        print(f"   Annual Volatility: {max_sharpe['volatility']*100:.2f}%")
        print(f"   Sharpe Ratio: {max_sharpe['sharpe']:.2f}")
        print(f"   95% VaR (Daily): {self.optimizer.calculate_var(max_sharpe['weights'])*100:.2f}%")
        print(f"\n   Asset Allocation:")
        for ticker, weight in zip(self.optimizer.tickers, max_sharpe['weights']):
            print(f"   {ticker}: {weight*100:.2f}%")
        
        print(f"\n\n💎 Minimum Volatility Portfolio:")
        print(f"   Expected Annual Return: {min_vol['return']*100:.2f}%")
        print(f"   Annual Volatility: {min_vol['volatility']*100:.2f}%")
        print(f"   95% VaR (Daily): {self.optimizer.calculate_var(min_vol['weights'])*100:.2f}%")
        print(f"\n   Asset Allocation:")
        for ticker, weight in zip(self.optimizer.tickers, min_vol['weights']):
            print(f"   {ticker}: {weight*100:.2f}%")
        
        print(f"\n\n🤖 MACHINE LEARNING MODEL PERFORMANCE:")
        print("-" * 80)
        print(f"   Model Type: Random Forest Regressor")
        print(f"   Training R² Score: {ml_results['train_score']:.4f}")
        print(f"   Testing R² Score: {ml_results['test_score']:.4f}")
        
        print("\n" + "="*80)
        print("Generating interactive visualizations...")
        print("="*80 + "\n")
