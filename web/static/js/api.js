/**
 * API Client for ML Trading Bot
 */
const API = {
    baseURL: '/api',

    async get(endpoint) {
        try {
            const r = await fetch(`${this.baseURL}${endpoint}`);
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return await r.json();
        } catch (e) {
            console.warn('API GET error:', endpoint, e.message);
            return null;
        }
    },

    async post(endpoint, data) {
        try {
            const r = await fetch(`${this.baseURL}${endpoint}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return await r.json();
        } catch (e) {
            console.warn('API POST error:', endpoint, e.message);
            return null;
        }
    }
};
