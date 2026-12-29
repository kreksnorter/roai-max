-- Optional separate TI-Nspire Lua document. Uses the actual TI math server.
-- Paste into the TI-Nspire Computer Software script editor as a new document.
-- Type expression, Enter to evaluate. Manually transfer result to RoAI.
platform.apiLevel = '2.0'
local expr, result = "", ""
function on.paint(gc)
    gc:setColorRGB(17,24,39)
    gc:fillRect(0,0,platform.window:width(),platform.window:height())
    gc:setColorRGB(230,241,255)
    gc:setFont("sansserif","b",12)
    gc:drawString("RoAI CAS companion",8,8,"top")
    gc:setFont("sansserif","r",10)
    gc:drawString("Expression:",8,32,"top")
    gc:drawString(expr:sub(-42),8,48,"top")
    gc:drawString("Enter = evaluate; Esc = clear",8, 70,"top")
    gc:drawString("Result:",8,92,"top")
    for i=1,math.min(#result,180),44 do
        gc:drawString(result:sub(i,i+43),8,108+math.floor((i-1)/44)*15,"top")
    end
end
function on.charIn(ch)
    if #expr + #ch <= 180 then expr=expr..ch end
    platform.window:invalidate()
end
function on.backspaceKey()
    expr=expr:sub(1,-2);platform.window:invalidate()
end
function on.enterKey()
    if expr~="" then
        local ok,value,err=pcall(math.evalStr,expr)
        if ok and value~=nil then result=tostring(value)
        elseif ok then result="CAS error: "..tostring(err)
        else result="CAS error: "..tostring(value) end
    end
    platform.window:invalidate()
end
function on.escapeKey()
    expr="";result="";platform.window:invalidate()
end
