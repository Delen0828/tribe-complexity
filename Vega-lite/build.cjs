// npm install --no-save vega@5.33.0 sharp@0.35.5, then node build.cjs.
// Optional arguments select an existing installation of either dependency.
const fs = require('node:fs');
const path = require('node:path');
const vega = require(process.argv[2] || 'vega');
const sharp = require(process.argv[3] || 'sharp');
const local = name => path.join(__dirname, name);
const read = name => fs.readFileSync(local(name), 'utf8');
const rows = vega.read(read('visualization_complexity.csv'), {type:'csv'});
const cars = JSON.parse(read('data/cars.json')).filter(c => c.Horsepower > 0 && c.Miles_per_Gallon > 0);
const origins = ['USA','Europe','Japan'];
const mean = a => a.reduce((sum,v)=>sum+v,0)/a.length;
const year = c => Number(c.Year.slice(0,4));
const fuel = a => mean(a.map(c=>c.Miles_per_Gallon));
const groups = origins.map(o=>cars.filter(c=>c.Origin===o));
const averages = groups.map(fuel);
const width=360, height=228, ink='#263b40', accent='#28635e', grid='#b5c4c1';
const esc = s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');

function linearFit(xs,ys) {
  const mx=mean(xs), my=mean(ys);
  const slope=xs.reduce((sum,x,i)=>sum+(x-mx)*(ys[i]-my),0)/xs.reduce((sum,x)=>sum+(x-mx)**2,0);
  return {slope,intercept:my-slope*mx};
}
const years=Array.from({length:6},(_,i)=>1974+i);
const series=groups.map((g,i)=>{
  const values=years.map(y=>fuel(g.filter(c=>year(c)===y)));
  const {slope,intercept}=linearFit(years,values);
  const fitted=years.map(y=>slope*y+intercept);
  const rmse=Math.sqrt(mean(values.map((v,j)=>(v-fitted[j])**2)));
  return {origin:origins[i],values,fitted,rmse};
});
const ranked=[...series].sort((a,b)=>a.rmse-b.rmse);
const xs=cars.map(c=>c.Horsepower), ys=cars.map(c=>c.Miles_per_Gallon);
const models=[{name:'Linear horsepower model',...linearFit(xs,ys),params:2},
  {name:'Mean-only model',slope:0,intercept:mean(ys),params:1}].map(m=>{
    // Conditional two-part code: x and model family known to the decoder.
    // 1 model-selector bit, 64 bits per coefficient, signed gamma-coded residuals.
    const residualBits=ys.reduce((sum,y,i)=>{
      const r=Math.round(y*10)-Math.round(10*(m.intercept+m.slope*xs[i]));
      const u=r<0?-2*r-1:2*r;
      return sum+1+2*Math.floor(Math.log2(u+1));
    },0);
    return {...m,bits:1+64*m.params+residualBits};
  }).sort((a,b)=>a.bits-b.bits);

function chart(subject,k){
  const marks=[], data=[];
  function layer(type,values,constants={}){
    if(!values.length)return;
    const name='d'+data.length;
    data.push({name,values});
    const update=Object.fromEntries(Object.keys(values[0]).map(a=>[a,{field:a}]));
    for(const [a,v] of Object.entries(constants))update[a]={value:v};
    marks.push({type,from:{data:name},encode:{update}});
  }
  const rect=(x,y,w,h,fill)=>layer('rect',[{x,y,width:w,height:h,fill}]);
  const rule=(x,y,x2,y2,stroke=grid,strokeWidth=1)=>layer('rule',[{x,y,x2,y2,stroke,strokeWidth}]);
  function text(x,y,value,size=12,align='left',weight='normal',fill=ink){
    layer('text',[{x,y,text:value,fontSize:size,align,fontWeight:weight,fill}],{font:'Arial',baseline:'middle'});
  }
  function heading(title,sub){text(12,18,title,15,'left','bold');if(sub)text(12,41,sub,12);}
  const locations=[75,180,285], base=188, barScale=3.6;
  function bars({fill=()=>accent,segment=0,depth=false,mark='bar',size=13,weight='normal',names=origins,format=v=>v.toFixed(1)}={}){
    rule(21,base,339,base);
    averages.forEach((v,i)=>{
      const x=locations[i], y=base-barScale*v;
      if(mark==='bar'){
        rect(x-21,y,42,base-y,fill(i));
        if(depth){
          // Use the existing ink and background. No extra face colors.
          layer('path',[{path:`M${x-21},${y}l6,-5h42l-6,5 M${x+21},${y}l6,-5v${base-y}l-6,5`}],{stroke:accent,strokeWidth:1,fillOpacity:0});
        }
        for(let t=segment;t>0&&t<v-0.5;t+=segment)rect(x-21,base-barScale*t-1.5,42,3,'white');
      }else layer('symbol',[{x,y}],{shape:'circle',fill:accent,size:85});
      text(x,y-13,format(v,i),size,'center',weight);
      text(x,207,names[i],size,'center',weight);
    });
  }
  const economyTitle='Fuel economy by origin';
  const economySub='Mean miles per gallon · 392 cars';
  const X=h=>45+(h-40)*1.48, Y=v=>190-v*2.85;
  function scatterAxes(density=0){
    for(const h of [50,100,150,200])text(X(h),201,h,11,'center');
    for(const m of [10,20,30,40])text(35,Y(m),m,11,'right');
    if(density){
      for(let h=50;h<=225;h+=density===1?50:25)rule(X(h),54,X(h),190,grid);
      for(let m=10;m<=45;m+=density===1?10:5)rule(45,Y(m),335,Y(m),grid);
    }
    rule(45,190,335,190);rule(45,54,45,190);
    text(190,219,'Horsepower (hp)',12,'center');text(10,59,'mpg',11);
  }
  function points(shape='circle'){
    // Vega normalizes shapes differently. Give square and circle equal geometric area.
    layer('symbol',cars.map(c=>({x:X(c.Horsepower),y:Y(c.Miles_per_Gallon)})),
      {size:shape==='square'?14:14*4/Math.PI,shape,fill:accent});
  }
  const trendX=i=>41+47*i, trendY=v=>186-(v-10)*4.5;
  function timeAxes(){
    for(const v of [10,20,30]){text(31,trendY(v),v,11,'right');rule(41,trendY(v),278,trendY(v));}
    years.forEach((y,i)=>text(trendX(i),202,y,11,'center'));
    text(159,220,'Model year',12,'center');
  }
  function trace(values,stroke=accent,dashed=false){
    const coordinates=values.map((v,i)=>({x:trendX(i),y:trendY(v)}));
    layer('line',coordinates,{stroke,strokeWidth:dashed?1:1.7,...(dashed?{strokeDash:[3,3]}:{})});
    if(!dashed)layer('symbol',coordinates,{size:22,fill:stroke});
  }
  let description='';
  switch(subject){
    case 'Pixel information':
    case 'Color distribution':{
      const bins=Array.from({length:8},(_,i)=>cars.filter(c=>c.Miles_per_Gallon>=8+5*i&&c.Miles_per_Gallon<13+5*i).length);
      const peak=Math.max(...bins), threshold=[13,18,23][k];
      heading('Most cars cluster below 28 mpg',subject==='Pixel information'?'Cars per 5-mpg interval':'Dark bars begin at '+threshold+' mpg');
      const shades=['#a9b7b5','#748f8c','#426e69','#234f4c'];
      bins.forEach((n,i)=>{
        const x=44+37*i,y=184-108*n/peak;
        const shade=k===0?2:k===1?(n>peak/2?3:0):Math.min(3,Math.floor(n/peak*4));
        const fill=subject==='Pixel information'?shades[shade]:shades[8+5*i>=threshold?3:0];
        rect(x,y,33,184-y,fill);text(x+16,y-11,n,11,'center');text(x,199,8+5*i,11,'center');
      });
      rule(44,184,337,184);text(338,199,48,11,'center');text(184,218,'Fuel economy (mpg)',12,'center');
      description='Bar labels count cars. The horizontal scale gives interval boundaries.';break;
    }
    case 'Visual clutter':
    case 'Shape':
      heading('Higher horsepower, lower fuel economy','392 cars · one mark per car');
      scatterAxes(subject==='Visual clutter'?k:0);points(subject==='Shape'&&k?'square':'circle');break;
    case 'Objects':
      heading(economyTitle,economySub);bars({segment:[0,10,5][k]});break;
    case 'Multiplicity':
    case 'Grouping':{
      heading('Fuel economy rose in all three origins','Mean miles per gallon by model-year period');
      const periods=[[1970,1974],[1975,1979]];
      periods.forEach(([lo,hi],p)=>{
        const center=92+p*176;
        text(center,63,lo+'–'+hi,12,'center','bold');
        const gap=subject==='Grouping'?(k?34:176/3):44;
        groups.forEach((g,i)=>{
          const v=fuel(g.filter(c=>year(c)>=lo&&year(c)<=hi));
          const x=center+(i-1)*gap,y=187-v*3.3;
          rect(x-8,y,16,187-y,accent);text(x,y-10,v.toFixed(1),11,'center');
          text(x,203,origins[i],11,'center');
        });
        if(subject==='Multiplicity'&&k)rule(center-76,187,center+76,187);
      });
      if(subject!=='Multiplicity'||!k)rule(16,187,344,187);
      if(subject==='Multiplicity'&&k){
        for(const x of [6,182]){rule(x,52,x+172,52);rule(x,52,x,214);rule(x,214,x+172,214);rule(x+172,52,x+172,214);}
      }
      break;
    }
    case 'Dimensionality':
    case 'Color design':
    case 'Embellishments':
      heading(economyTitle,economySub);
      bars({depth:subject==='Dimensionality'&&k===1,fill:()=>subject==='Color design'&&!k?'#565656':accent});
      if(subject==='Embellishments'&&k){for(const y of [3,224])rule(3,y,357,y,accent);for(const x of [3,357])rule(x,3,x,224,accent);}
      break;
    case 'Chart type and encoding':
      heading(economyTitle,economySub);bars({mark:k?'bar':'point'});break;
    case 'Text coverage':
      heading(economyTitle,economySub);bars({weight:k?'bold':'normal'});break;
    case 'Text amount and size':
      heading(economyTitle,economySub);bars({size:[11,14,17][k]});break;
    case 'Text roles':{
      const fact='Japan leads at 30.5 mpg';
      heading(economyTitle,k?'Mean miles per gallon':fact);
      bars();
      if(k){text(210,56,fact,12,'right');rule(215,56,267,72,ink);}
      else text(12,56,'Mean miles per gallon');
      break;
    }
    case 'Lexical difficulty':
      heading(economyTitle,'Mean miles per gallon · 392 '+(k?'automobiles':'cars'));
      bars();break;
    case 'Numeric versus verbal content':
      heading(economyTitle,'Mean miles per gallon · nearest whole number');
      bars({format:(v,i)=>k?String(Math.round(v)):['twenty','twenty-eight','thirty'][i]});break;
    case 'Variables':{
      heading('How do cars differ by origin?','Means across 392 cars');
      const cols=[['MPG',averages],['Power (hp)',groups.map(g=>mean(g.map(c=>c.Horsepower)))],
        ['Weight (lb)',groups.map(g=>mean(g.map(c=>c.Weight_in_lbs)))]];
      text(15,74,'Origin',12,'left','bold');
      origins.forEach((o,i)=>{text(15,103+i*39,o,13);rule(15,120+i*39,344,120+i*39);});
      cols.slice(0,k+1).forEach(([name,vals],j)=>{
        const x=144+90*j;text(x,74,name,12,'right','bold');
        vals.forEach((v,i)=>text(x,103+i*39,v.toFixed(j?0:1),14,'right'));
      });break;
    }
    case 'Series and observations':
      heading('Fuel economy by model year','Annual mean miles per gallon by origin');
      timeAxes();
      series.slice(0,k+1).forEach(s=>{
        trace(s.values);text(284,trendY(s.values.at(-1)),s.origin,12);
      });break;
    case 'Data type':{
      heading('Fuel economy across the fleet','392 cars · empirical fuel-economy distribution');
      const sorted=[...ys].sort((a,b)=>a-b);
      const chartY=v=>184-v*2.6;
      [0,20,40].forEach(v=>{text(35,chartY(v),v,11,'right');rule(45,chartY(v),333,chartY(v));});
      layer('line',sorted.map((v,i)=>({x:45+287*i/(sorted.length-1),y:chartY(k?v:Math.round(v/5)*5)})),{stroke:accent,strokeWidth:2});
      [0,25,50,75,100].forEach(v=>text(45+2.87*v,199,v+'%',11,'center'));
      text(185,218,'Share of cars, sorted by mpg',12,'center');text(10,59,'mpg',11);break;
    }
    case 'Configuration and regularity':{
      const s=ranked[k];
      heading(s.origin+' · fuel economy by year','Annual mean mpg · dashed linear fit');
      timeAxes();trace(s.fitted,ink,true);trace(s.values);
      text(344,59,'RMSE '+s.rmse.toFixed(1)+' mpg',11,'right');break;
    }
    case 'Model-based description length':{
      const m=models[k];
      heading(m.name,'392 cars · '+m.bits.toLocaleString('en-US')+' model + residual bits');
      scatterAxes();points();
      const a=Math.min(...xs),b=Math.max(...xs);
      rule(X(a),Y(m.intercept+m.slope*a),X(b),Y(m.intercept+m.slope*b),'#171c1b',2);
      description='Both fits encode the same mpg readings to 0.1 mpg, conditional on horsepower.';break;
    }
    default:throw Error('Missing chart for '+subject);
  }
  return {description,spec:{width,height,padding:0,autosize:'none',background:'white',data,marks}};
}

async function render(spec){
  const view=new vega.View(vega.parse(spec),{renderer:'none'});
  try{return await view.toSVG();}finally{view.finalize();}
}

function connectedRegions(mask){
  const stack=new Int32Array(mask.length);
  let regions=0;
  for(let i=0;i<mask.length;i++){
    if(!mask[i])continue;
    let size=1,area=0;
    stack[0]=i;mask[i]=0;
    while(size){
      const p=stack[--size],x=p%width,y=Math.floor(p/width);
      area++;
      for(let yy=Math.max(0,y-1);yy<=Math.min(height-1,y+1);yy++){
        for(let xx=Math.max(0,x-1);xx<=Math.min(width-1,x+1);xx++){
          const q=yy*width+xx;
          if(mask[q]){mask[q]=0;stack[size++]=q;}
        }
      }
    }
    if(area>=4)regions++;
  }
  return regions;
}

async function measure(svg,spec){
  const raster=image=>sharp(Buffer.from(image)).flatten({background:'white'}).removeAlpha().toColourspace('srgb').raw().toBuffer();
  const textSpec={...spec,marks:spec.marks.filter(m=>m.type==='text')};
  const [rgb,glyphs]=await Promise.all([raster(svg),render(textSpec).then(raster)]);
  const n=width*height, gray=new Uint8Array(n),mask=new Uint8Array(n);
  const bins=new Uint32Array(256),hist=new Map();
  let textPixels=0,edges=0;
  for(let i=0;i<n;i++){
    const j=3*i,r=rgb[j],g=rgb[j+1],b=rgb[j+2],color=r*65536+g*256+b;
    hist.set(color,(hist.get(color)||0)+1);
    gray[i]=Math.round(.2126*r+.7152*g+.0722*b);
    bins[gray[i]]++;mask[i]=gray[i]<230;
    if(.2126*glyphs[j]+.7152*glyphs[j+1]+.0722*glyphs[j+2]<230)textPixels++;
    if((i%width&&Math.abs(gray[i]-gray[i-1])>=32)||(i>=width&&Math.abs(gray[i]-gray[i-width])>=32))edges++;
  }
  const entropy=bins.reduce((s,f)=>f?s-(f/n)*Math.log2(f/n):s,0);
  const texts=textSpec.marks.flatMap(m=>spec.data.find(d=>d.name===m.from.data).values);
  const strings=texts.map(d=>String(d.text)).join(' ');
  return {hist,entropy,edges,regions:connectedRegions(mask),textPixels,
    words:(strings.match(/[A-Za-z]+(?:-[A-Za-z]+)*/g)||[]).length,
    numbers:(strings.match(/\d+(?:[,.]\d+)*/g)||[]).length};
}

function imageDifferences(a,b){
  let overlap=0;
  for(const [color,count] of a.hist)overlap+=Math.min(count,b.hist.get(color)||0);
  const n=width*height, delta=n-overlap;
  const changes={};
  if(Math.abs(a.entropy-b.entropy)>1e-9)changes['Pixel information']=`Grayscale entropy ${a.entropy.toFixed(4)} → ${b.entropy.toFixed(4)} bits/pixel.`;
  if(delta)changes['Color distribution']=`RGB histogram distance ${(100*delta/n).toFixed(3)}% of pixel mass.`;
  if(a.edges!==b.edges)changes.Shape=`Edge pixels ${a.edges} → ${b.edges} on the same canvas.`;
  if(a.regions!==b.regions)changes.Objects=`Foreground components ${a.regions} → ${b.regions}.`;
  if(a.textPixels!==b.textPixels)changes['Text coverage']=`Text ink ${a.textPixels} → ${b.textPixels} pixels.`;
  if(a.words!==b.words)changes['Text amount and size']=`Word count ${a.words} → ${b.words}.`;
  if(a.words!==b.words||a.numbers!==b.numbers)changes['Numeric versus verbal content']=`Numeric/word tokens ${a.numbers}/${a.words} → ${b.numbers}/${b.words}.`;
  return changes;
}

const notes={
 'Pixel information':'Fill repeats bin count; bar geometry carries the exact same counts at all levels.',
 'Color distribution':'The threshold changes which bars are emphasized. Both colors, the bin boundaries and all counts stay fixed.',
 'Multiplicity':'Same six period–origin means, mark positions and scale in both layouts.',
 'Shape':'All 392 observations retain their coordinates; only the equal-area symbol outline changes.',
 'Lexical difficulty':'The reference corpus records “cars” 109,717,836 times and “automobiles” 5,099,074 times.',
 'Series and observations':'Every added origin has six annual means. All lines use the same ink, scale and years.',
 'Data type':'Granularity of the same physical measurement changes. Recorded mpg is reported to finite precision.',
 'Configuration and regularity':'Each level uses one origin over the same six years. Origin identity, fleet composition and the number of cars underlying each mean also change.',
 'Model-based description length':'Same observed cars and precision. Code = 1 selector bit + 64 bits per coefficient + signed Elias gamma residuals in tenths of mpg. Horsepower is known to the decoder.'
};
const quote=x=>/[",\r\n]/.test(x)?'"'+x.replaceAll('"','""')+'"':x;
async function build(){
  const sections=[], subjects=new Set(rows.map(r=>r.subject));
  const maxLevels=Math.max(...rows.map(r=>JSON.parse(r.levels).length));
  for(const category of new Set(rows.map(r=>r.category))){
    const panels=[];
    for(const row of rows.filter(r=>r.category===category)){
      const levels=JSON.parse(row.levels),manual=JSON.parse(row.design_confounds),figures=[],audit=[];
      if(levels.length!==manual.length)throw Error('Incomplete audit for '+row.subject);
      const targetStats=[];
      let previous;
      for(const [i,title] of levels.entries()){
        const {spec,description}=chart(row.subject,i);
        const svg=await render(spec), metrics=await measure(svg,spec);
        const target={ 'Pixel information':metrics.entropy, Shape:metrics.edges, Objects:metrics.regions, 'Text coverage':metrics.textPixels }[row.subject];
        if(target!==undefined)targetStats.push(target);
        const changes={...manual[i]};
        if(i){
          for(const [name,reason] of Object.entries(imageDifferences(previous,metrics))){
            changes[name]=[changes[name],reason].filter(Boolean).join(' ');
          }
        }
        delete changes[row.subject];
        for(const name of Object.keys(changes))if(!subjects.has(name))throw Error('Unknown confound '+name);
        const pop=row.subject==='Configuration and regularity'&&i?'Different origin, fleet composition and underlying annual sample sizes.':'';
        audit.push({against:i||null,subjects:changes,...(pop?{population:pop}:{})});
        const items=Object.entries(changes).map(([name,why])=>`<li><b>${esc(name)}</b> · ${esc(why)}</li>`);
        if(pop)items.push('<li><b>Population</b> · '+esc(pop)+'</li>');
        const auditHtml=i?`<details><summary>Confounds vs. level ${i} (${items.length})</summary><ul>${items.join('')}</ul></details>`:'<span class="reference">Reference level</span>';
        const visibleText=spec.marks.filter(m=>m.type==='text').flatMap(m=>spec.data.find(d=>d.name===m.from.data).values.map(d=>d.text)).join(' · ');
        figures.push(`<figure><figcaption><small>Level ${i+1}</small>${esc(title)}</figcaption><div class="plot" role="img" aria-label="${esc([visibleText,description].filter(Boolean).join('. '))}">${svg}</div>${auditHtml}</figure>`);
        previous=metrics;
      }
      row.confounds=JSON.stringify(audit);
      if(targetStats.length&&targetStats.some((v,i)=>i&&v<=targetStats[i-1]))throw Error('Target does not increase: '+row.subject+' '+targetStats);
      row.target_measure=targetStats.length?JSON.stringify({unit:{'Pixel information':'bits per pixel',Shape:'edge pixels',Objects:'foreground components','Text coverage':'text pixels'}[row.subject],values:targetStats}):'';
      panels.push(`<section class="panel"><div><h3>${esc(row.subject)}</h3></div>${figures.join('')}</section>`);
    }
    sections.push(`<section class="category"><h2>${esc(category)}</h2>${panels.join('\n')}</section>`);
  }
  const methods=Object.entries(notes).map(([s,n])=>`<li><b>${esc(s)}</b> · ${esc(n)}</li>`).join('');
  const html=read('template.html').replace('<!-- NOTES -->',methods).replace('<!-- GALLERY -->',sections.join('\n')).replace('--levels:3','--levels:'+maxLevels);
  fs.writeFileSync(local('index.html'),html);
  const columns=['category','subject','measurement','levels','design_confounds','confounds','target_measure'];
  fs.writeFileSync(local('visualization_complexity.csv'),[columns.join(','),...rows.map(r=>columns.map(c=>quote(r[c])).join(','))].join('\n')+'\n');
}
build().catch(error=>{console.error(error);process.exitCode=1;});
