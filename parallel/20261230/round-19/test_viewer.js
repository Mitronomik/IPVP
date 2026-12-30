// Offline logic check. No browser, third-party library or network required.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/map.html','utf8');
const elements={};
const document={getElementById(id){
 return elements[id]??={selectedIndex:0,options:[],add(x){this.options.push(x)}};
}};
const code=html.split('<script>')[1].split('</script>')[0];
vm.runInNewContext(code+`
assert.equal(data.length,1024);
let grows=0;
for(let i=0;i<data.length;i++){
 goto(i);
 assert.equal(index(),i);
 grows+=data[i].act;
 assert.equal((el('map').innerHTML.match(/<rect /g)||[]).length,data[i].n**2);
 for(let k=0;k<4;k++){
   el('step').selectedIndex=k;
   render();
   for(const id of ['scene','actions','branches','map']){
     assert(!/NaN|undefined|Infinity/.test(el(id).innerHTML));
   }
   assert.equal((el('actions').innerHTML.match(/<tr/g)||[]).length,5);
   assert.equal((el('actions').innerHTML.match(/class="pick"/g)||[]).length,1);
 }
}
assert.equal(grows,47);
el('next').onclick();assert.equal(index(),0);
el('grow').onclick();assert.equal(data[index()].act,1);
`,{document,assert,Option:function(title,id){this.label=title;this.id=id}});
console.log('1024 graphs, 4096 movement views, 47 expansions and both navigation buttons OK');
