(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var result = $("result");
  var examples = { ask: [], check: [] };

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function withCitations(parent, text) {
    text.split(/(\[[^\[\]]{1,80}\])/).forEach(function (part) {
      if (/^\[[^\[\]]+\]$/.test(part)) parent.appendChild(el("span", "citation", part.slice(1, -1)));
      else if (part) parent.appendChild(document.createTextNode(part));
    });
  }

  function heading(text) { return el("h2", null, text); }

  function sourceList(sources, title) {
    if (!sources || !sources.length) return null;
    var wrap = document.createDocumentFragment();
    wrap.appendChild(heading(title || "Sources"));
    var list = el("ul", "try-sources");
    sources.forEach(function (s) {
      var item = el("li");
      var box = el("details", "try-source");
      var sum = el("summary");
      sum.appendChild(el("span", "citation", s.id));
      sum.appendChild(el("strong", null, s.title));
      box.appendChild(sum);
      box.appendChild(el("p", null, s.snippet));
      item.appendChild(box);
      list.appendChild(item);
    });
    wrap.appendChild(list);
    return wrap;
  }

  function verdictRow(label, cls, ms) {
    var row = el("div", "try-verdict");
    row.appendChild(el("span", "status-chip " + cls, label));
    row.appendChild(el("span", "try-ms", ms + " ms"));
    return row;
  }

  function showAsk(d) {
    var answered = d.decision === "answer";
    result.replaceChildren(verdictRow(answered ? "Answered" : "Refused", answered ? "answer" : "refuse", d.ms));
    if (answered) {
      var p = el("p", "try-answer");
      withCitations(p, d.answer);
      result.appendChild(p);
      result.appendChild(el("p", "try-hint", "Every sentence is tied to a source and was checked against it before being shown."));
    } else {
      result.appendChild(el("p", "try-reason", d.reason || "The approved sources do not cover this question."));
      (d.suggestions || []).forEach(function (s) { result.appendChild(el("p", "try-hint", s)); });
      if (d.reason_code) result.appendChild(el("p", "try-hint", "Reason code: " + d.reason_code));
    }
    var src = sourceList(d.sources, answered ? "Sources" : "Closest sources, none used");
    if (src) result.appendChild(src);
  }

  function showCheck(d) {
    var labels = { pass: "Pass", fail: "Fail", review: "Review" };
    result.replaceChildren(verdictRow(labels[d.decision] || d.decision, d.decision, d.ms));
    result.appendChild(el("p", "try-reason", d.reason));
    result.appendChild(el("p", "try-hint", "Reason code: " + d.reason_code));
    if (d.claims.length) {
      result.appendChild(heading("Claims"));
      var list = el("ul", "try-claims");
      d.claims.forEach(function (c) {
        var item = el("li", "try-claim" + (c.grounded ? "" : " bad"));
        item.appendChild(el("span", "try-claim-mark", c.grounded ? "Supported" : "Not supported"));
        var body = el("div");
        var p = el("p");
        withCitations(p, c.text);
        body.appendChild(p);
        var notes = (c.issues || []).slice();
        if (notes.length) {
          var ul = el("ul", "try-issues");
          notes.forEach(function (n) { ul.appendChild(el("li", null, n)); });
          body.appendChild(ul);
        }
        item.appendChild(body);
        list.appendChild(item);
      });
      result.appendChild(list);
    }
    var src = sourceList(d.sources);
    if (src) result.appendChild(src);
  }

  function fail(message) {
    result.replaceChildren(el("p", "try-error", message));
  }

  function send(url, body, show, button) {
    result.hidden = false;
    result.setAttribute("aria-busy", "true");
    result.replaceChildren(el("p", "try-hint", "Checking against the sources..."));
    button.disabled = true;
    fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
      })
      .then(function (r) {
        if (r.ok) show(r.data);
        else if (r.status === 422) fail("Please enter a question of at least 3 characters" + (url.indexOf("check") > -1 ? " and an answer." : "."));
        else fail(typeof r.data.detail === "string" ? r.data.detail : "Something went wrong. Try again.");
      })
      .catch(function () { fail("Could not reach the demo. Try again."); })
      .then(function () {
        button.disabled = false;
        result.setAttribute("aria-busy", "false");
        result.scrollIntoView({ block: "nearest", behavior: "smooth" });
      });
  }

  function chips(container, items, onPick) {
    items.forEach(function (ex) {
      var b = el("button", "chip", ex.label);
      b.type = "button";
      b.addEventListener("click", function () { onPick(ex); });
      container.appendChild(b);
    });
  }

  function select(name) {
    ["ask", "check"].forEach(function (n) {
      var on = n === name;
      $("tab-" + n).setAttribute("aria-selected", String(on));
      $("tab-" + n).tabIndex = on ? 0 : -1;
      $("panel-" + n).hidden = !on;
    });
    result.hidden = true;
  }

  ["ask", "check"].forEach(function (n) {
    var tab = $("tab-" + n);
    tab.addEventListener("click", function () { select(n); });
    tab.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        var other = n === "ask" ? "check" : "ask";
        select(other);
        $("tab-" + other).focus();
      }
    });
  });

  $("form-ask").addEventListener("submit", function (e) {
    e.preventDefault();
    send("/api/demo/ask", { question: $("ask-q").value }, showAsk, e.target.querySelector("button[type=submit]"));
  });
  $("form-check").addEventListener("submit", function (e) {
    e.preventDefault();
    send("/api/demo/check", { question: $("check-q").value, answer: $("check-a").value }, showCheck,
      e.target.querySelector("button[type=submit]"));
  });

  fetch("/api/demo/examples").then(function (r) { return r.json(); }).then(function (data) {
    chips($("ask-chips"), data.ask, function (ex) {
      $("ask-q").value = ex.question;
      $("form-ask").requestSubmit();
    });
    chips($("check-chips"), data.check, function (ex) {
      $("check-q").value = ex.question;
      $("check-a").value = ex.answer;
      $("form-check").requestSubmit();
    });
    var link = /^(ask|check)-(\d+)$/.exec(new URLSearchParams(location.search).get("try") || "");
    if (link && data[link[1]][+link[2]]) {
      select(link[1]);
      $(link[1] + "-chips").children[+link[2]].click();
    }
  }).catch(function () { /* the forms still work without the examples */ });
})();
