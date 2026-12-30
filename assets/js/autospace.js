// 中西文混排：在中文与英文/数字紧贴的位置插入一个真实空格。
// 用普通空格字符，宽度与手打空格一致；原本已有空格或其他空白的位置
// 不满足“紧贴”条件，不会重复插入。代码和公式内部跳过。
(function () {
  var CJK = "\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff";
  var CJK_LATIN = new RegExp("([" + CJK + "])([A-Za-z0-9])", "g");
  var LATIN_CJK = new RegExp("([A-Za-z0-9])([" + CJK + "])", "g");
  var SKIP_SELECTOR = "pre, code, kbd, samp, script, style, textarea, .katex, .katex-display";

  function inSkippedElement(node) {
    for (var el = node.parentElement; el; el = el.parentElement) {
      if (el.matches && el.matches(SKIP_SELECTOR)) {
        return true;
      }
    }
    return false;
  }

  function addSpaces(root) {
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, null);
    var node;
    while ((node = walker.nextNode())) {
      var text = node.nodeValue;
      if (!/[A-Za-z0-9]/.test(text) || inSkippedElement(node)) {
        continue;
      }
      var spaced = text.replace(CJK_LATIN, "$1 $2").replace(LATIN_CJK, "$1 $2");
      if (spaced !== text) {
        node.nodeValue = spaced;
      }
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".post-title, .post-content").forEach(addSpaces);
  });
})();
