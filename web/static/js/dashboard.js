/**
 * Dashboard — Global utilities, WebSocket, toast notifications
 */

// ---- Toast Notifications ----
function showToast(message, type = 'info') {
    const icons = { success: 'bi-check-circle', error: 'bi-x-circle', info: 'bi-info-circle', warning: 'bi-exclamation-triangle' };
    const colors = { success: 'var(--accent-green)', error: 'var(--accent-red)', info: 'var(--accent-primary)', warning: 'var(--accent-amber)' };

    const toast = document.createElement('div');
    toast.className = 'toast-custom';
    toast.innerHTML = `<i class="bi ${icons[type] || icons.info}" style="color:${colors[type]};font-size:18px;"></i> ${message}`;
    document.getElementById('toast-container').appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(100%)';
        toast.style.transition = 'all 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// ---- Status Polling ----
function updateStatus() {
    API.get('/status').then(data => {
        if (!data) return;
        const badge = document.getElementById('status-badge');
        const text = document.getElementById('status-text');

        if (data.status === 'running') {
            badge.className = 'status-badge active';
            text.textContent = 'Running';
        } else if (data.status === 'training') {
            badge.className = 'status-badge active';
            text.textContent = 'Training';
        } else if (data.status === 'error') {
            badge.className = 'status-badge error';
            text.textContent = 'Error';
        } else {
            badge.className = 'status-badge idle';
            text.textContent = 'Idle';
        }
    });
}

// ---- Initialize ----
$(document).ready(function() {
    updateStatus();
    setInterval(updateStatus, 10000);
});
