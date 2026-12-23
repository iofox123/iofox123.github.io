const { escapeHTML } = require('hexo-util');

hexo.extend.tag.register('hello', args => {
  const name = escapeHTML(args.join(' ') || 'Hexo');
  console.log(name);
  return `<p class="hello-plugin">Hello, ${name}!</p>`;
});


console.log('hello plugin loaded');