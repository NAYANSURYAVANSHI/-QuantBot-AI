/**
 * Charts — Plotly.js + Chart.js Visualization Library
 */
const Charts = {

    // ---- Plotly Candlestick ----
    plotCandlestick(containerId, candles, symbol) {
        const dates = candles.map(c => c.time);
        const trace = {
            x: dates,
            open: candles.map(c => c.open),
            high: candles.map(c => c.high),
            low: candles.map(c => c.low),
            close: candles.map(c => c.close),
            type: 'candlestick',
            increasing: { line: { color: '#10b981' }, fillcolor: '#10b981' },
            decreasing: { line: { color: '#ef4444' }, fillcolor: '#ef4444' },
            name: symbol
        };

        const volumeTrace = {
            x: dates,
            y: candles.map(c => c.volume),
            type: 'bar',
            marker: {
                color: candles.map(c => c.close >= c.open ? 'rgba(16,185,129,0.3)' : 'rgba(239,68,68,0.3)')
            },
            yaxis: 'y2',
            name: 'Volume',
            showlegend: false
        };

        const layout = {
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            font: { family: 'Inter, sans-serif', color: '#94a3b8', size: 11 },
            margin: { t: 10, b: 40, l: 50, r: 20 },
            xaxis: {
                type: 'date',
                gridcolor: 'rgba(255,255,255,0.04)',
                linecolor: 'rgba(255,255,255,0.06)',
                rangeslider: { visible: false }
            },
            yaxis: {
                gridcolor: 'rgba(255,255,255,0.04)',
                linecolor: 'rgba(255,255,255,0.06)',
                side: 'right',
                domain: [0.25, 1]
            },
            yaxis2: {
                gridcolor: 'rgba(255,255,255,0.02)',
                domain: [0, 0.2],
                showticklabels: false
            },
            showlegend: false,
            dragmode: 'pan'
        };

        Plotly.newPlot(containerId, [trace, volumeTrace], layout, {
            responsive: true,
            displayModeBar: false
        });
    },

    // ---- Plotly Equity Curve ----
    plotEquityCurve(containerId, labels, values) {
        const trace = {
            x: labels,
            y: values,
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            line: { color: '#6366f1', width: 2, shape: 'spline' },
            fillcolor: 'rgba(99,102,241,0.08)',
            name: 'Portfolio'
        };

        const layout = {
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            font: { family: 'Inter, sans-serif', color: '#94a3b8', size: 11 },
            margin: { t: 10, b: 40, l: 60, r: 20 },
            xaxis: {
                gridcolor: 'rgba(255,255,255,0.04)',
                linecolor: 'rgba(255,255,255,0.06)',
            },
            yaxis: {
                gridcolor: 'rgba(255,255,255,0.04)',
                linecolor: 'rgba(255,255,255,0.06)',
                tickprefix: '$',
                tickformat: ',.0f'
            },
            showlegend: false
        };

        Plotly.newPlot(containerId, [trace], layout, {
            responsive: true,
            displayModeBar: false
        });
    },

    // ---- Plotly Confidence Gauge ----
    plotConfidenceGauge(containerId, value) {
        const color = value > 70 ? '#10b981' : value > 40 ? '#f59e0b' : '#ef4444';

        const data = [{
            type: 'indicator',
            mode: 'gauge+number',
            value: value,
            number: { suffix: '%', font: { size: 28, color: '#f1f5f9', family: 'JetBrains Mono' } },
            gauge: {
                axis: {
                    range: [0, 100],
                    tickwidth: 1,
                    tickcolor: 'rgba(255,255,255,0.1)',
                    dtick: 25
                },
                bar: { color: color, thickness: 0.3 },
                bgcolor: 'rgba(255,255,255,0.03)',
                borderwidth: 0,
                steps: [
                    { range: [0, 40], color: 'rgba(239,68,68,0.08)' },
                    { range: [40, 70], color: 'rgba(245,158,11,0.08)' },
                    { range: [70, 100], color: 'rgba(16,185,129,0.08)' }
                ],
                threshold: {
                    line: { color: color, width: 2 },
                    thickness: 0.8,
                    value: value
                }
            }
        }];

        const layout = {
            paper_bgcolor: 'transparent',
            font: { color: '#94a3b8', family: 'Inter' },
            margin: { t: 20, b: 0, l: 30, r: 30 },
            height: 200
        };

        Plotly.newPlot(containerId, data, layout, {
            responsive: true,
            displayModeBar: false
        });
    }
};
