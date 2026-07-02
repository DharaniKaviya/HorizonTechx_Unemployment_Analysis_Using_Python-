/* =============================================================
   Unemployment Analysis Dashboard — app.js
   Horizon TechX Data Science Internship
   ============================================================= */

'use strict';

/* ── DOM References ─────────────────────────────────────────── */
const navbar    = document.getElementById('navbar');
const hamburger = document.getElementById('hamburger');
const navLinks  = document.getElementById('navLinks');
const backTop   = document.getElementById('backTop');
const lightbox  = document.getElementById('lightbox');
const lbImg     = document.getElementById('lbImg');
const lbTitle   = document.getElementById('lbTitle');
const lbClose   = document.getElementById('lbClose');
const lbBackdrop= document.getElementById('lbBackdrop');
const lbPrev    = document.getElementById('lbPrev');
const lbNext    = document.getElementById('lbNext');

/* ── Lightbox image registry ────────────────────────────────── */
let lbImages = []; // filled from expand buttons
let lbIndex  = 0;

/* ═══════════════════════════════════════════════════════════════
   1. NAVBAR — scroll effect + active link highlighting
═══════════════════════════════════════════════════════════════ */
function onScroll() {
  // Navbar shadow
  if (window.scrollY > 20) {
    navbar.classList.add('scrolled');
  } else {
    navbar.classList.remove('scrolled');
  }

  // Back-to-top button
  if (window.scrollY > 400) {
    backTop.classList.add('visible');
  } else {
    backTop.classList.remove('visible');
  }

  // Active nav link — highlight the current section
  const sections = document.querySelectorAll('section[id]');
  let current = '';
  sections.forEach(sec => {
    const top = sec.getBoundingClientRect().top;
    if (top <= 90) current = sec.id;
  });
  document.querySelectorAll('.nav-link').forEach(link => {
    link.classList.toggle('active', link.dataset.section === current);
  });
}

window.addEventListener('scroll', onScroll, { passive: true });

/* ── Mobile hamburger ────────────────────────────────────────── */
hamburger.addEventListener('click', () => {
  navLinks.classList.toggle('open');
});
// Close on link click
navLinks.querySelectorAll('.nav-link').forEach(link => {
  link.addEventListener('click', () => navLinks.classList.remove('open'));
});

/* ── Back to top ─────────────────────────────────────────────── */
backTop.addEventListener('click', () => {
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

/* ═══════════════════════════════════════════════════════════════
   2. COUNTER ANIMATION — hero stats & KPI cards
═══════════════════════════════════════════════════════════════ */
function animateCounter(el, target, decimals = 0, suffix = '', duration = 1600) {
  const start     = performance.now();
  const startVal  = 0;
  const fmt       = v => (decimals > 0 ? v.toFixed(decimals) : Math.round(v).toString()) + suffix;

  function frame(now) {
    const elapsed  = now - start;
    const progress = Math.min(elapsed / duration, 1);
    // Ease out cubic
    const eased    = 1 - Math.pow(1 - progress, 3);
    el.textContent = fmt(startVal + (target - startVal) * eased);
    if (progress < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

/* Hero stats */
function startHeroCounters() {
  document.querySelectorAll('.hero-stat').forEach((stat, i) => {
    const val    = parseFloat(stat.dataset.value);
    const suffix = stat.dataset.suffix || '';
    const el     = document.getElementById(`hs${i}`);
    if (el) animateCounter(el, val, 0, suffix, 1800);
  });
}

/* KPI values */
function startKpiCounters() {
  document.querySelectorAll('.kpi-val[data-target]').forEach(el => {
    const target   = parseFloat(el.dataset.target);
    const decimals = parseInt(el.dataset.decimals || '0');
    const suffix   = el.dataset.suffix || '';
    animateCounter(el, target, decimals, suffix, 1600);
  });
}

/* ═══════════════════════════════════════════════════════════════
   3. INTERSECTION OBSERVER — reveal-on-scroll + trigger counters
═══════════════════════════════════════════════════════════════ */
const revealObserver = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('visible');
      revealObserver.unobserve(entry.target);
    }
  });
}, { threshold: 0.1 });

// Add reveal class to key elements
function initReveal() {
  const targets = [
    '.kpi-card', '.chart-card', '.insight-card', '.conc-card',
    '.trend-card', '.plotly-card', '.chart-card-lg',
    '.impact-stat', '.tl-phase', '.tech-badge', '.covid-bar-card',
  ];
  document.querySelectorAll(targets.join(',')).forEach((el, i) => {
    el.classList.add('reveal');
    el.style.transitionDelay = `${(i % 6) * 60}ms`;
    revealObserver.observe(el);
  });
}

/* Trigger KPI counters when overview section appears */
const kpiObserver = new IntersectionObserver((entries) => {
  if (entries[0].isIntersecting) {
    startKpiCounters();
    kpiObserver.disconnect();
  }
}, { threshold: 0.3 });
const overviewSection = document.getElementById('overview');
if (overviewSection) kpiObserver.observe(overviewSection);

/* Hero counters — trigger when page is loaded */
window.addEventListener('load', () => {
  startHeroCounters();
  initReveal();
});

/* ═══════════════════════════════════════════════════════════════
   4. COVID BAR ANIMATION — animate era bars into view
═══════════════════════════════════════════════════════════════ */
const eraBarObserver = new IntersectionObserver((entries) => {
  if (entries[0].isIntersecting) {
    document.querySelectorAll('.era-fill').forEach(bar => {
      bar.classList.add('animated');
    });
    eraBarObserver.disconnect();
  }
}, { threshold: 0.4 });
const covidBarCard = document.querySelector('.covid-bar-card');
if (covidBarCard) eraBarObserver.observe(covidBarCard);

/* ═══════════════════════════════════════════════════════════════
   5. CHART FILTER TABS
═══════════════════════════════════════════════════════════════ */
const edaTabs = document.getElementById('edaTabs');
const edaGrid = document.getElementById('edaGrid');

if (edaTabs && edaGrid) {
  edaTabs.querySelectorAll('.chart-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      // Active state
      edaTabs.querySelectorAll('.chart-tab').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');

      const filter = tab.dataset.filter;

      edaGrid.querySelectorAll('.chart-card').forEach(card => {
        const match = filter === 'all' || card.dataset.category === filter;
        card.classList.toggle('hidden', !match);
        if (match) {
          // Re-trigger reveal animation
          card.classList.remove('visible');
          setTimeout(() => card.classList.add('visible'), 20);
        }
      });
    });
  });
}

/* ═══════════════════════════════════════════════════════════════
   6. LIGHTBOX
═══════════════════════════════════════════════════════════════ */
function buildLbRegistry() {
  lbImages = [];
  document.querySelectorAll('.btn-expand').forEach(btn => {
    lbImages.push({ src: btn.dataset.img, title: btn.dataset.title });
  });
}

function openLightbox(index) {
  lbIndex = index;
  const item = lbImages[index];
  lbImg.src     = item.src;
  lbImg.alt     = item.title;
  lbTitle.textContent = item.title;
  lightbox.classList.add('open');
  document.body.style.overflow = 'hidden';
}

function closeLightbox() {
  lightbox.classList.remove('open');
  document.body.style.overflow = '';
}

function lbNavigate(dir) {
  lbIndex = (lbIndex + dir + lbImages.length) % lbImages.length;
  const item = lbImages[lbIndex];
  lbImg.style.opacity = '0';
  lbImg.style.transform = `translateX(${dir * 40}px)`;
  setTimeout(() => {
    lbImg.src = item.src;
    lbImg.alt = item.title;
    lbTitle.textContent = item.title;
    lbImg.style.transition = 'opacity 0.25s, transform 0.25s';
    lbImg.style.opacity = '1';
    lbImg.style.transform = 'translateX(0)';
    setTimeout(() => { lbImg.style.transition = ''; }, 260);
  }, 100);
}

// Attach expand buttons
function attachExpandButtons() {
  buildLbRegistry();
  document.querySelectorAll('.btn-expand').forEach((btn, i) => {
    btn.addEventListener('click', () => openLightbox(i));
  });
}

lbClose.addEventListener('click', closeLightbox);
lbBackdrop.addEventListener('click', closeLightbox);
lbPrev.addEventListener('click', () => lbNavigate(-1));
lbNext.addEventListener('click', () => lbNavigate(1));

// Keyboard navigation
document.addEventListener('keydown', e => {
  if (!lightbox.classList.contains('open')) return;
  if (e.key === 'Escape')      closeLightbox();
  if (e.key === 'ArrowLeft')   lbNavigate(-1);
  if (e.key === 'ArrowRight')  lbNavigate(1);
});

/* ═══════════════════════════════════════════════════════════════
   7. SMOOTH NAV SCROLL
═══════════════════════════════════════════════════════════════ */
document.querySelectorAll('a[href^="#"]').forEach(link => {
  link.addEventListener('click', e => {
    const target = document.querySelector(link.getAttribute('href'));
    if (target) {
      e.preventDefault();
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  });
});

/* ═══════════════════════════════════════════════════════════════
   8. CHART CARD TILT EFFECT (subtle 3-D on mouse move)
═══════════════════════════════════════════════════════════════ */
function initTilt() {
  document.querySelectorAll('.kpi-card, .insight-card').forEach(card => {
    card.addEventListener('mousemove', e => {
      const rect = card.getBoundingClientRect();
      const cx   = rect.left + rect.width  / 2;
      const cy   = rect.top  + rect.height / 2;
      const dx   = (e.clientX - cx) / (rect.width  / 2);
      const dy   = (e.clientY - cy) / (rect.height / 2);
      card.style.transform = `translateY(-5px) rotateX(${-dy * 4}deg) rotateY(${dx * 4}deg)`;
    });
    card.addEventListener('mouseleave', () => {
      card.style.transform = '';
    });
  });
}

/* ═══════════════════════════════════════════════════════════════
   9. SCROLL PROGRESS BAR (thin top gradient bar)
═══════════════════════════════════════════════════════════════ */
function createProgressBar() {
  const bar = document.createElement('div');
  bar.id = 'scrollProgress';
  Object.assign(bar.style, {
    position: 'fixed',
    top: '0',
    left: '0',
    height: '3px',
    width: '0%',
    background: 'linear-gradient(90deg, #4f8ef7, #9b6dff, #e91e8c)',
    zIndex: '1001',
    transition: 'width 0.1s linear',
    pointerEvents: 'none',
  });
  document.body.prepend(bar);

  window.addEventListener('scroll', () => {
    const total = document.documentElement.scrollHeight - window.innerHeight;
    const pct   = total > 0 ? (window.scrollY / total) * 100 : 0;
    bar.style.width = pct + '%';
  }, { passive: true });
}

/* ═══════════════════════════════════════════════════════════════
   10. ACTIVE SECTION INDICATOR — animated underline on nav
═══════════════════════════════════════════════════════════════ */
function updateNavIndicator() {
  // Already handled by onScroll() adding 'active' class
}

/* ═══════════════════════════════════════════════════════════════
   INIT — call everything on DOMContentLoaded
═══════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', () => {
  createProgressBar();
  attachExpandButtons();
  initTilt();
  onScroll(); // set initial state
});
