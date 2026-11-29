/* Small behaviours shared by every page. */
(function () {
  // If a page-to-page fade gets interrupted, ignore it quietly.
  window.addEventListener('pagereveal', function (e) {
    if (e.viewTransition) {
      e.viewTransition.ready.catch(function () {});
      e.viewTransition.finished.catch(function () {});
    }
  });
  window.addEventListener('pageswap', function (e) {
    if (e.viewTransition) {
      e.viewTransition.ready.catch(function () {});
      e.viewTransition.finished.catch(function () {});
    }
  });

  // Typeset LaTeX. The build leaves math as \\(...\\) or \\[...\\] inside .arithmatex
  // elements, and only pages with math load KaTeX.
  function typeset() {
    if (!window.katex) return;
    Array.prototype.forEach.call(document.querySelectorAll('.arithmatex'), function (el) {
      var tex = el.textContent.trim();
      var display = tex.slice(0, 2) === '\\[';
      tex = tex.slice(2, -2);
      try { window.katex.render(tex, el, { displayMode: display, throwOnError: false }); } catch (e) {}
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', typeset);
  else typeset();

  // Contents panel on long posts and notes: mark the section being read, show
  // its subsections, and on small screens open and close the list.
  (function () {
    var toc = document.querySelector('.toc');
    if (!toc) return;
    var toggle = toc.querySelector('.toc-toggle');
    var current = toc.querySelector('.toc-current');
    var list = toc.querySelector('.toc-list');
    var wide = window.matchMedia('(min-width: 64rem)');
    var entries = [];
    Array.prototype.forEach.call(toc.querySelectorAll('a[href^="#"]'), function (a) {
      var target = document.getElementById(decodeURIComponent(a.getAttribute('href').slice(1)));
      if (target) entries.push({ link: a, target: target });
    });
    if (!entries.length) return;

    function setOpen(open) {
      toc.classList.toggle('is-open', open);
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    }
    toggle.addEventListener('click', function () { setOpen(!toc.classList.contains('is-open')); });
    list.addEventListener('click', function (e) { if (e.target.closest('a')) setOpen(false); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') setOpen(false); });

    var active = null;
    function update() {
      // The section being read is the last heading above a line near the top of the screen.
      var line = (wide.matches ? 0 : toc.offsetHeight) + 40;
      var found = entries[0];
      for (var i = 0; i < entries.length; i++) {
        if (entries[i].target.getBoundingClientRect().top <= line) found = entries[i];
        else break;
      }
      if (found === active) return;
      active = found;
      Array.prototype.forEach.call(toc.querySelectorAll('.is-current, .is-active'), function (el) {
        el.classList.remove('is-current', 'is-active');
      });
      found.link.classList.add('is-current');
      var top = found.link.parentNode;
      while (top.parentNode !== list) top = top.parentNode;
      top.classList.add('is-active');
      current.textContent = found.link.textContent;
      // Keep the marked entry in view inside the panel without moving the page.
      if (wide.matches) {
        var box = toc.getBoundingClientRect(), row = found.link.getBoundingClientRect();
        if (row.top < box.top + 48) toc.scrollTop -= box.top + 48 - row.top;
        else if (row.bottom > box.bottom - 24) toc.scrollTop += row.bottom - box.bottom + 24;
      }
    }
    var queued = false;
    function schedule() {
      if (queued) return;
      queued = true;
      requestAnimationFrame(function () { queued = false; update(); });
    }
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    window.addEventListener('load', schedule);
    update();
  })();

  // "Copy address" buttons: copy the value in data-copy and say so.
  Array.prototype.forEach.call(document.querySelectorAll('[data-copy]'), function (button) {
    var status = button.parentNode.querySelector('[data-copy-status]');
    function say(text) {
      if (!status) return;
      status.textContent = text;
      setTimeout(function () { status.textContent = ''; }, 2500);
    }
    button.addEventListener('click', function () {
      try {
        navigator.clipboard.writeText(button.getAttribute('data-copy')).then(
          function () { say('Copied'); },
          function () { say("Couldn't copy. Select the address instead."); }
        );
      } catch (e) { say("Couldn't copy. Select the address instead."); }
    });
  });
})();
