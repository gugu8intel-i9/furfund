function features(a){return{dog:+(a.type==='dog'),log_age:Math.log1p(a.age),mixed:+a.mixed,female:+(a.gender==='female'),
group:+(a.gender==='group'),size:a.size,fur:a.fur,vaccinated:+a.vaccinated,dewormed:+a.dewormed,sterilized:+a.sterilized,
health:a.health,log_quantity:Math.log1p(a.quantity),free:+(a.fee===0),photos:Math.min(Math.max(a.photos,0),10),video:+a.video,
named:+!['','no name','unnamed'].includes(a.name.trim().toLowerCase()),log_desc:Math.log1p([...a.description.trim()].length)}}
function predict(m,x){let z=m.intercept;m.features.forEach((f,i)=>{const v=Array.isArray(x)?x[i]:x[f];z+=m.coef[i]*(v-m.mean[i])/m.scale[i]});return 1/(1+Math.exp(-z))}
if(typeof module!=='undefined')module.exports={features,predict};
