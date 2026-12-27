window.addEventListener('scroll', () => {
  const nav = document.querySelector('.nav');
  if (!nav) return;
  nav.style.background = window.scrollY > 20
    ? 'rgba(17, 17, 20, 0.95)'
    : 'rgba(17, 17, 20, 0.8)';
});
