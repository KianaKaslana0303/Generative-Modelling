subjects=[
'a red canoe floating on a mountain lake surrounded by pines',
'a snow leopard resting on a rocky ledge',
'a crowded seaside market with striped awnings and fruit stalls',
'a tiny robot watering a cactus in a blue pot',
'a train emerging from a tunnel in a snowy valley',
'a white castle above a sea of clouds',
'two dancers on a wooden stage beneath hanging lanterns',
'a stack of pancakes with blueberries and maple syrup',
'a sunlit library with a spiral staircase and tall arched windows',
'a bicycle with a basket of tulips outside a bakery']
styles=['natural light photograph','watercolor on textured paper','cinematic photograph at dusk','colorful vector illustration','impressionist oil painting','black and white film photograph','detailed graphite drawing','paper cutout art','miniature diorama','vintage travel poster']
cases=[subjects[i]+', '+styles[(i+j)%10] for j in range(10) for i in range(10)]
