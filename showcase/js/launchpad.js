/**
 * ADAM Launchpad: telemetry, featured deck, filterable catalog, pinned/recent bars and preview modal,
 * all driven by site_map.json (pages[] from scripts/build_pages_site.py; falls back to categories[].items[]).
 */
(function () {
    'use strict';
    const PIN_KEY = 'adam_launchpad_pins';
    const RECENT_KEY = 'adam_launchpad_recent';
    const PAGE_SIZE = 60;
    const esc = (s) => String(s ?? '').replace(/[&<>"'`]/g, (c) => '&#' + c.charCodeAt(0) + ';');
    const $ = (id) => document.getElementById(id);
    const state = { pages: [], byPath: new Map(), category: 'All', query: '', sort: 'featured', limit: PAGE_SIZE };

    const load = (key) => { try { return JSON.parse(localStorage.getItem(key)) || []; } catch (e) { return []; } };
    const save = (key, value) => localStorage.setItem(key, JSON.stringify(value));

    function normalize(siteMap) {
        if (Array.isArray(siteMap.pages) && siteMap.pages.length) return siteMap.pages;
        const pages = [];
        (siteMap.categories || []).forEach((cat) => (cat.items || []).forEach((item) => pages.push({
            title: item.name, path: item.link, category: cat.name, description: item.description || '',
            last_modified: '', featured: false
        })));
        return pages;
    }

    function card(p, compact) {
        const pinned = load(PIN_KEY).includes(p.path);
        const date = p.last_modified ? p.last_modified.slice(0, 10) : '';
        return `<div class="lp-card${p.featured ? ' lp-featured' : ''}${compact ? ' lp-compact' : ''}" data-path="${esc(p.path)}">
            <div class="lp-card-top"><span class="lp-cat">${esc(p.category)}</span>
                <button class="lp-pin${pinned ? ' on' : ''}" data-act="pin" title="${pinned ? 'Unpin' : 'Pin'}" aria-label="${pinned ? 'Unpin' : 'Pin'} ${esc(p.title)}">&#9733;</button></div>
            <h3 class="mono">${esc(p.title)}</h3>
            ${compact ? '' : `<p>${esc(p.description)}</p>`}
            <div class="lp-card-foot"><span class="lp-path mono">${esc(p.path)}</span>${date ? `<span class="lp-date mono">${esc(date)}</span>` : ''}</div>
            <div class="lp-actions"><button class="cyber-btn" data-act="preview">Preview</button>
                <a class="cyber-btn" data-act="launch" href="${esc(p.path)}">Launch &rarr;</a></div>
        </div>`;
    }

    function renderTelemetry(siteMap) {
        const counts = {};
        state.pages.forEach((p) => { counts[p.category] = (counts[p.category] || 0) + 1; });
        const order = siteMap.category_order || Object.keys(counts).sort();
        const built = siteMap.generated_at ? siteMap.generated_at.replace('T', ' ').replace('Z', ' UTC') : 'committed map (unbuilt)';
        $('lp-telemetry').innerHTML = `<div class="lp-stat"><b>${state.pages.length}</b><span>pages indexed</span></div>`
            + (siteMap.stats ? `<div class="lp-stat"><b>${siteMap.stats.showcase}</b><span>showcase</span></div><div class="lp-stat"><b>${siteMap.stats.harvested}</b><span>harvested</span></div>` : '')
            + order.filter((c) => counts[c]).map((c) => `<div class="lp-stat"><b>${counts[c]}</b><span>${esc(c)}</span></div>`).join('')
            + `<div class="lp-stat lp-build"><b class="mono">${esc(built)}</b><span>build</span></div>`;
        $('lp-pills').innerHTML = ['All'].concat(order.filter((c) => counts[c]))
            .map((c) => `<button class="lp-pill${c === state.category ? ' on' : ''}" data-cat="${esc(c)}">${esc(c)}${c === 'All' ? '' : ` <small>${counts[c]}</small>`}</button>`).join('');
    }

    function renderFeatured() {
        const featured = state.pages.filter((p) => p.featured && p.path !== 'index.html').slice(0, 4);
        $('lp-featured').innerHTML = featured.map((p) => card(p, false)).join('');
        $('lp-featured-wrap').hidden = !featured.length;
    }

    function renderBars() {
        [[PIN_KEY, 'lp-pinned'], [RECENT_KEY, 'lp-recent']].forEach(([key, id]) => {
            const items = load(key).map((path) => state.byPath.get(path)).filter(Boolean);
            $(id).innerHTML = items.length
                ? items.map((p) => `<a class="lp-chip mono" href="${esc(p.path)}" data-path="${esc(p.path)}" data-act="launch">${esc(p.title)}</a>`).join('')
                : `<span class="lp-empty mono">${key === PIN_KEY ? 'Star a card to pin it here.' : 'Pages you launch or preview appear here.'}</span>`;
        });
    }

    function score(p, q) {
        const hay = `${p.title} ${p.category} ${p.path} ${p.description}`.toLowerCase();
        return q.split(/\s+/).every((term) => hay.includes(term));
    }

    function renderCatalog() {
        const q = state.query.trim().toLowerCase();
        let list = state.pages.filter((p) => (state.category === 'All' || p.category === state.category) && (!q || score(p, q)));
        const byTitle = (a, b) => a.title.localeCompare(b.title);
        if (state.sort === 'az') list.sort(byTitle);
        else if (state.sort === 'recent') list.sort((a, b) => (b.last_modified || '').localeCompare(a.last_modified || '') || byTitle(a, b));
        else list.sort((a, b) => (b.featured - a.featured) || (a.path.split('/').length - b.path.split('/').length) || byTitle(a, b));
        $('lp-count').textContent = `${list.length} result${list.length === 1 ? '' : 's'}`;
        $('lp-catalog').innerHTML = list.slice(0, state.limit).map((p) => card(p, false)).join('')
            || '<div class="lp-empty mono">No pages match.</div>';
        $('lp-more').hidden = list.length <= state.limit;
    }

    function remember(path) {
        save(RECENT_KEY, [path].concat(load(RECENT_KEY).filter((x) => x !== path)).slice(0, 8));
    }

    function openPreview(p) {
        remember(p.path);
        $('lp-modal-title').textContent = p.title;
        $('lp-modal-frame').src = p.path;
        $('lp-modal-launch').href = p.path;
        $('lp-modal').hidden = false;
        renderBars();
    }

    function closePreview() {
        $('lp-modal').hidden = true;
        $('lp-modal-frame').src = 'about:blank';
    }

    function onClick(e) {
        const actEl = e.target.closest('[data-act]');
        const host = e.target.closest('[data-path]');
        if (!actEl || !host) return;
        const p = state.byPath.get(host.dataset.path);
        if (!p) return;
        if (actEl.dataset.act === 'pin') {
            const pins = load(PIN_KEY);
            save(PIN_KEY, pins.includes(p.path) ? pins.filter((x) => x !== p.path) : pins.concat(p.path));
            renderBars(); renderFeatured(); renderCatalog();
        } else if (actEl.dataset.act === 'preview') {
            openPreview(p);
        } else if (actEl.dataset.act === 'launch') {
            remember(p.path);
        }
    }

    function bind() {
        document.querySelector('.lp-root').addEventListener('click', onClick);
        $('lp-pills').addEventListener('click', (e) => {
            const pill = e.target.closest('[data-cat]');
            if (!pill) return;
            state.category = pill.dataset.cat; state.limit = PAGE_SIZE;
            document.querySelectorAll('.lp-pill').forEach((b) => b.classList.toggle('on', b === pill));
            renderCatalog();
        });
        $('lp-search').addEventListener('input', (e) => { state.query = e.target.value; state.limit = PAGE_SIZE; renderCatalog(); });
        $('lp-sort').addEventListener('change', (e) => { state.sort = e.target.value; renderCatalog(); });
        $('lp-more').addEventListener('click', () => { state.limit += PAGE_SIZE; renderCatalog(); });
        $('lp-modal-close').addEventListener('click', closePreview);
        $('lp-modal').addEventListener('click', (e) => { if (e.target.id === 'lp-modal') closePreview(); });
        $('lp-modal-launch').addEventListener('click', closePreview);
        document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('lp-modal').hidden) closePreview(); });
        $('lp-palette').addEventListener('click', () => {
            if (window.adamNavigator && window.adamNavigator._toggleCommandPalette) window.adamNavigator._toggleCommandPalette();
            else $('lp-search').focus();
        });
    }

    async function init() {
        let siteMap = {};
        try {
            const res = await fetch('site_map.json');
            if (res.ok) siteMap = await res.json();
        } catch (e) {
            console.warn('[Launchpad] site_map.json unavailable', e);
        }
        state.pages = normalize(siteMap);
        state.pages.forEach((p) => state.byPath.set(p.path, p));
        renderTelemetry(siteMap);
        renderFeatured();
        renderBars();
        renderCatalog();
        bind();
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
